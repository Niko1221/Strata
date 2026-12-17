// src/spec/solospec_test.cpp - SoloSpec core: the chain, the tree, the scorer and the pack.
//
// Checks the ported reference math (issue #9903) on hand-computed cases and on structural properties the reference
// pins down:
//   1. the two-pass acceptance recurrence and the carry (rollout.py, incl. its row mapping and mask exclusion);
//   2. the one-pass scorer's logits assembly (head.py: features, log_softmax over K + 1, valid_slots);
//   3. best-first tree construction with the reference's tie-breaks and sentinel padding;
//   4. the accept walk (the reference's {((0,1,3),5), ((0,2,4),6)} example);
//   5. the shift into the next round (PackedTree.build's committed/root semantics);
//   6. an SSPK pack round-trip (container, q8_0 decode, gathers).
// Every expected number below is either hand-computed or derived in the test by an independent transcription of
// the reference formula (marked in place).
#include "strata/spec/solospec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

using strata::spec::SolospecChain;
using strata::spec::SolospecConfig;
using strata::spec::SolospecHead;
using strata::spec::SolospecRows;
using strata::spec::SolospecTree;
using strata::spec::SspkPack;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bool near(float a, float b, float tol = 2e-5f) { return std::fabs(a - b) <= tol; }

// A head whose learned terms are all zero except the named ones: the scorer then reduces to
// z[k] = lp[k] * exp(log_a + mlp[K+1]) + unary[k] (+ the terms named), zn = none + bn + mlp[K].
SolospecHead zero_head(int depth, int rank, int hid, int mh) {
    SolospecHead h;
    h.T.assign((size_t) depth * 21 * 20, 0.0f);
    h.log_a.assign((size_t) depth, 0.0f);
    h.bn.assign((size_t) depth, 0.0f);
    h.eq.assign((size_t) depth, 0.0f);
    h.g.assign((size_t) depth * (size_t) rank, 0.0f);
    h.gh.assign((size_t) depth * (size_t) rank, 0.0f);
    h.M.assign((size_t) rank * (size_t) rank, 0.0f);
    h.Wh.assign((size_t) rank * 8, 0.0f);
    h.Wm.assign((size_t) mh * 8, 0.0f);
    h.w_tok.assign(8, 0.0f);
    h.cross.assign(42, 0.0f);
    h.ln_u.assign((size_t) rank, 1.0f);
    h.ln_u_b.assign((size_t) rank, 0.0f);
    h.ln_h.assign((size_t) rank, 1.0f);
    h.ln_h_b.assign((size_t) rank, 0.0f);
    h.mlp1_w.assign((size_t) hid * 147, 0.0f);
    h.mlp1_b.assign((size_t) hid, 0.0f);
    h.mlp2_w.assign((size_t) 22 * (size_t) hid, 0.0f);
    h.mlp2_b.assign(22, 0.0f);
    return h;
}

SolospecConfig small_cfg() {
    SolospecConfig c;
    c.depth = 2;
    c.k = 2;
    c.hidden = 8;
    c.rank = 4;
    c.hid = 4;
    c.mh = 2;
    c.vocab = 10;
    c.mask_token = 9;
    return c;
}

}  // namespace

int main() {
    std::printf("solospec_test\n");

    {   // 1. bf16 round-to-nearest-even (torch's float -> bfloat16)
        std::printf("bf16\n");
        check(strata::spec::solospec_bf16_round(1.0f) == 1.0f, "1.0 stays 1.0");
        check(strata::spec::solospec_bf16_round(0.5f) == 0.5f, "0.5 stays 0.5");
        // 1 + 2^-9: the bf16 mantissa has 7 fraction bits; round to nearest even keeps 1.0
        const float up = 1.0f + 1.0f / 512.0f;
        check(strata::spec::solospec_bf16_round(up) == 1.0f, "1 + 2^-9 rounds to 1.0 (even)");
        // 1 + 2^-8 + 2^-16: rounds up to the next bf16 value (1 + 2^-7)
        const float up2 = 1.0f + 1.0f / 128.0f + 1.0f / 65536.0f;
        check(strata::spec::solospec_bf16_round(up2) == 1.0f + 1.0f / 128.0f, "1 + 2^-8 + eps rounds up");
        check(strata::spec::solospec_bf16_round(-2.75f) == -2.75f, "-2.75 exact");
    }

    {   // 2. the two-pass acceptance recurrence (rollout.py's cumprod)
        std::printf("chain accept\n");
        SolospecConfig c = small_cfg();
        c.width = 4;
        SolospecChain ch(c);
        ch.begin(100);
        ch.set_proposal(1, 11);
        ch.set_proposal(2, 22);
        ch.set_proposal(3, 33);
        // verifier rows: 11, 22, 33, 44 -> every proposal matches its predecessor's prediction: full accept
        ch.set_verifier_row(0, 11);
        ch.set_verifier_row(1, 22);
        ch.set_verifier_row(2, 33);
        ch.set_verifier_row(3, 44);
        int32_t bonus = -1;
        int count = -1;
        const int a = ch.accept(&bonus, &count);
        check(a == 3, "full accept: a == 3");
        check(bonus == 44, "full accept: the bonus is the last verifier row");
        check(count == 4, "count == 1 + accepted");
        // reject at the first row
        SolospecChain ch2(c);
        ch2.begin(100);
        ch2.set_proposal(1, 11);
        ch2.set_proposal(2, 22);
        ch2.set_verifier_row(0, 99);
        ch2.set_verifier_row(1, 22);
        const int a2 = ch2.accept(&bonus, &count);
        check(a2 == 0 && bonus == 99, "reject at row 0: a == 0, the bonus is verifier[0]");
        check(count == 1, "reject at row 0: count == 1");
        // partial: one accepted, then a mismatch
        SolospecChain ch3(c);
        ch3.begin(100);
        ch3.set_proposal(1, 11);
        ch3.set_proposal(2, 22);
        ch3.set_verifier_row(0, 11);
        ch3.set_verifier_row(1, 98);
        ch3.set_verifier_row(2, 22);
        const int a3 = ch3.accept(&bonus, &count);
        check(a3 == 1 && bonus == 98 && count == 2, "partial accept: a == 1, bonus == verifier[1]");
    }

    {   // 3. the carry (rollout.py: rows count..width-2 -> block rows 1..width-count-1, mask excluded, softmax)
        std::printf("chain carry\n");
        SolospecConfig c = small_cfg();
        c.width = 6;
        c.carry_k = 3;
        SolospecChain ch(c);
        ch.begin(5);   // pending token 5
        ch.set_proposal(1, 11);
        ch.set_proposal(2, 12);
        ch.set_proposal(3, 13);
        ch.set_proposal(4, 14);
        ch.set_proposal(5, 15);
        // verifier rows 0..5; accept stops after one match (proposal[1] == verifier[0], proposal[2] != verifier[1])
        ch.set_verifier_row(0, 11);
        ch.set_verifier_row(1, 91);
        ch.set_verifier_row(2, 92);
        ch.set_verifier_row(3, 93);
        ch.set_verifier_row(4, 94);
        ch.set_verifier_row(5, 95);
        int32_t bonus = -1;
        int count = -1;
        check(ch.accept(&bonus, &count) == 1 && count == 2, "one accepted, count 2");
        // candidate source: 4 candidates per verifier row, row 2's second candidate is the mask token (dropped)
        const int32_t ids[4] = {101, 9, 103, 104};
        std::vector<float> lg((size_t) 6 * 4);
        const float row_logits[6][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {1.0f, 2.0f, 3.0f, 4.0f},   // verifier row 2 -> block row 1
            {1.0f, 1.0f, 1.0f, 1.0f},   // verifier row 3 -> block row 2
            {5.0f, 4.0f, 3.0f, 2.0f},   // verifier row 4 -> block row 3
            {0.0f, 0.0f, 0.0f, 0.0f},
        };
        for (int r = 0; r < 6; ++r) {
            for (int j = 0; j < 4; ++j) lg[(size_t) r * 4 + j] = row_logits[r][j];
        }
        const int moved = ch.carry(bonus, count, ids, lg.data(), 4);
        check(moved == 3, "carry moved the 3 rows below width-count-1");
        // row 0: the bonus one-hot
        check(ch.grid_ids()[0] == bonus && ch.grid_weights()[0] == 1.0f, "carry row 0: the bonus one-hot");
        // row 1 = verifier row 2's top-3 with the mask token dropped: tokens 104, 103, 101 by logit 4, 3, 1
        const int32_t* r1 = ch.grid_ids() + 1 * 3;
        const float* w1 = ch.grid_weights() + 1 * 3;
        check(r1[0] == 104 && r1[1] == 103 && r1[2] == 101, "carry row 1: top candidates, mask dropped");
        const float z = std::exp(4.0f - 4.0f) + std::exp(3.0f - 4.0f) + std::exp(1.0f - 4.0f);
        check(near(w1[0], std::exp(0.0f) / z), "carry row 1: softmax over the survivors (weight 0)");
        check(near(w1[1], std::exp(-1.0f) / z) && near(w1[2], std::exp(-3.0f) / z), "carry row 1: softmax renormalized");
        // row 2 = verifier row 3, all-equal logits -> equal weights
        const float* w2 = ch.grid_weights() + 2 * 3;
        check(near(w2[0], 1.0f / 3.0f) && near(w2[1], 1.0f / 3.0f) && near(w2[2], 1.0f / 3.0f),
              "carry row 2: equal logits, equal weights");
        // row 4 (beyond width-count-1 = 3) reverted to one-hot mask
        const int32_t* r4 = ch.grid_ids() + 4 * 3;
        const float* w4 = ch.grid_weights() + 4 * 3;
        check(r4[0] == 9 && w4[0] == 1.0f && w4[1] == 0.0f, "carry tail: one-hot mask rows");
        // a fully accepted window carries nothing
        SolospecChain ch2(c);
        ch2.begin(5);
        for (int r = 1; r <= 5; ++r) ch2.set_proposal(r, 10 + r);
        for (int r = 0; r < 5; ++r) ch2.set_verifier_row(r, 11 + r);
        ch2.set_verifier_row(5, 16);
        int32_t b2 = -1;
        int c2 = -1;
        check(ch2.accept(&b2, &c2) == 5 && c2 == 6, "full accept: count == width");
        check(ch2.carry(b2, c2, ids, lg.data(), 4) == 0, "full accept: nothing carried");
        check(ch2.grid_ids()[0] == b2, "full accept: row 0 is the bonus");
    }

    {   // 4. split_at_eos
        std::printf("eos split\n");
        const int32_t stop[2] = {7, 8};
        const int32_t tok[5] = {1, 2, 8, 3, 7};
        int32_t term = -1;
        check(SolospecChain::split_at_eos(tok, 5, stop, 2, &term) == 2 && term == 8,
              "the first stop id ends the visible prefix");
        check(SolospecChain::split_at_eos(tok, 2, stop, 2, &term) == 2 && term == -1, "no stop id: everything visible");
    }

    {   // 5. the one-pass scorer, reduced to its logits assembly (all learned terms zero)
        std::printf("scorer (reduced)\n");
        SolospecConfig c = small_cfg();
        const SolospecHead h = zero_head(c.depth, c.rank, c.hid, c.mh);
        // lattice: row 0 live (candidates 100, 101 with lp -0.2/-0.8, none -1.0), row 1 padding
        const int K = c.k;
        const int D = c.depth;
        const int S = 21;
        std::vector<int32_t> ids((size_t) D * (size_t) K, c.mask_token);
        std::vector<float> lp((size_t) D * (size_t) K, -60.0f);
        std::vector<float> none((size_t) D, -60.0f);
        std::vector<float> hid((size_t) D * (size_t) c.hidden, 0.0f);
        std::vector<uint8_t> live((size_t) D, 0);
        ids[0] = 100;
        ids[1] = 101;
        lp[0] = -0.2f;
        lp[1] = -0.8f;
        none[0] = -1.0f;
        live[0] = 1;
        // gathered rows: unary 100 -> +0.3, 101 -> -0.1; child/parent rows all zero (g = gh = 0 kills them)
        std::vector<float> child((size_t) D * (size_t) K * (size_t) c.rank, 0.0f);
        std::vector<float> parent((size_t) D * (size_t) S * (size_t) c.rank, 0.0f);
        std::vector<float> unary((size_t) D * (size_t) K, 0.0f);
        unary[0] = 0.3f;
        unary[1] = -0.1f;
        SolospecRows rows;
        rows.ids = ids.data();
        rows.lp = lp.data();
        rows.none = none.data();
        rows.hidden = hid.data();
        rows.live = live.data();
        rows.root = 5;
        rows.child = child.data();
        rows.parent_u = parent.data();
        rows.unary_tok = unary.data();
        std::vector<float> out((size_t) D * (size_t) S * (size_t) K);
        strata::spec::solospec_head_scores(c, h, rows, out.data());
        // hand-computed: z[0] = lp + unary = 0.1, z[1] = -0.9, zn = -1.0 -> log_softmax over (0.1, -0.9, -1.0)
        const float lse = std::log(std::exp(0.1f) + std::exp(-0.9f) + std::exp(-1.0f));
        const size_t kRoot = ((size_t) 0 * (size_t) S + (size_t) K) * (size_t) K;
        check(near(out[kRoot + 0], 0.1f - lse), "slot K (root) candidate 0: lp * 1 + unary, log_softmax with the none slot");
        check(near(out[kRoot + 1], -0.9f - lse), "slot K candidate 1");
        // invalid slots carry -1e9
        bool invalid = true;
        for (int k = 0; k < K; ++k) invalid = invalid && out[((size_t) 0 * (size_t) S + (size_t) 0) * (size_t) K + k] == -1e9f;
        check(invalid, "row 0 child slots are masked (valid_slots)");
        invalid = false;
        for (int k = 0; k < K; ++k) invalid = invalid || out[((size_t) 1 * (size_t) S + (size_t) K) * (size_t) K + k] == -1e9f;
        check(invalid, "row 1 root slot is masked");
        // probabilities sum to less than 1; the complement is the none slot's mass
        const float p0 = std::exp(out[kRoot + 0]);
        const float p1 = std::exp(out[kRoot + 1]);
        check(p0 + p1 < 1.0f && p0 + p1 > 0.5f, "candidate mass below 1, the none slot holds the rest");
        check(near(p0 / (p0 + p1), std::exp(0.1f) / (std::exp(0.1f) + std::exp(-0.9f)), 1e-4f),
              "the none slot cancels in the candidate ratio");
    }

    {   // 6. the full scorer against an independent transcription of head.py (zeroed learned terms, live gate on)
        std::printf("scorer (independent check)\n");
        SolospecConfig c = small_cfg();
        const SolospecHead h = zero_head(c.depth, c.rank, c.hid, c.mh);
        // nonzero learned terms: log_a[0] = ln(2) (temperature 2 on row 0), bn[1] = 0.5, eq[0] = 1.0
        SolospecHead h2 = h;
        h2.log_a[0] = std::log(2.0f);
        h2.bn[1] = 0.5f;
        h2.eq[0] = 1.0f;
        const int K = c.k, D = c.depth, S = 21;
        std::vector<int32_t> ids((size_t) D * (size_t) K, c.mask_token);
        std::vector<float> lp((size_t) D * (size_t) K, -60.0f);
        std::vector<float> none((size_t) D, -60.0f);
        std::vector<float> hid((size_t) D * (size_t) c.hidden, 0.0f);
        std::vector<uint8_t> live((size_t) D, 0);
        ids[0] = 100; ids[1] = 101;
        lp[0] = -0.5f; lp[1] = -1.5f;
        none[0] = -0.3f;
        live[0] = 1;
        ids[K] = 200; ids[K + 1] = 201;   // row 1 live too
        lp[K] = -0.4f; lp[K + 1] = -2.0f;
        none[1] = -0.6f;
        live[1] = 1;
        std::vector<float> child((size_t) D * (size_t) K * (size_t) c.rank, 0.0f);
        std::vector<float> parent((size_t) D * (size_t) S * (size_t) c.rank, 0.0f);
        std::vector<float> unary((size_t) D * (size_t) K, 0.0f);
        unary[0] = 0.25f; unary[1] = -0.25f;
        unary[K] = 0.5f; unary[K + 1] = 0.0f;
        SolospecRows rows;
        rows.ids = ids.data();
        rows.lp = lp.data();
        rows.none = none.data();
        rows.hidden = hid.data();
        rows.live = live.data();
        rows.root = 7;
        rows.child = child.data();
        rows.parent_u = parent.data();
        rows.unary_tok = unary.data();
        std::vector<float> out((size_t) D * (size_t) S * (size_t) K);
        strata::spec::solospec_head_scores(c, h2, rows, out.data());
        // independent transcription of the reduced head (temperature, bn, eq with the root in every slot of row 0)
        // row 0, slot K: parent = root = 7; candidate 100 (no equality), 101 (no equality)
        {
            const float t0 = 2.0f;
            const float z[3] = {-0.5f * t0 + 0.25f, -1.5f * t0 - 0.25f, -0.3f};
            const float lse = std::log(std::exp(z[0]) + std::exp(z[1]) + std::exp(z[2]));
            check(near(out[((size_t) 0 * S + (size_t) K) * K + 0], z[0] - lse), "temperature scales lp on row 0");
            check(near(out[((size_t) 0 * S + (size_t) K) * K + 1], z[1] - lse), "row 0 slot K candidate 1");
        }
        // row 1, slot 0: parent = row 0 candidate 0 = 100; candidate 200/201: no equality; bn[1] = 0.5
        {
            const float t1 = 1.0f;
            const float z[3] = {-0.4f * t1 + 0.5f, -2.0f * t1 + 0.0f, -0.6f + 0.5f};
            const float lse = std::log(std::exp(z[0]) + std::exp(z[1]) + std::exp(z[2]));
            check(near(out[((size_t) 1 * S + (size_t) 0) * K + 0], z[0] - lse), "row 1 child slot: bn enters the none slot");
        }
        // eq: row 0, slot K with root also present as a candidate would gain eq; check a crafted equality case
        {
            std::vector<int32_t> ids2 = ids;
            ids2[1] = 7;   // candidate 1 IS the root: eq[0] = 1.0 adds 1.0 to its logit
            rows.ids = ids2.data();
            strata::spec::solospec_head_scores(c, h2, rows, out.data());
            const float t0 = 2.0f;
            const float z[3] = {-0.5f * t0 + 0.25f, -1.5f * t0 - 0.25f + 1.0f, -0.3f};
            const float lse = std::log(std::exp(z[0]) + std::exp(z[1]) + std::exp(z[2]));
            check(near(out[((size_t) 0 * S + (size_t) K) * K + 1], z[1] - lse), "eq[0] rewards the candidate that is the root");
            rows.ids = ids.data();
        }
    }

    {   // 7. best_first: order, tie-breaks, sentinel padding
        std::printf("best_first\n");
        SolospecConfig c = small_cfg();
        c.depth = 4;   // budget 5 nodes
        const SolospecHead h = zero_head(c.depth, c.rank, c.hid, c.mh);
        const int K = c.k, D = c.depth, S = 21;
        std::vector<int32_t> ids((size_t) D * (size_t) K, c.mask_token);
        std::vector<float> lp((size_t) D * (size_t) K, -60.0f);
        std::vector<float> none((size_t) D, -60.0f);
        std::vector<float> hid((size_t) D * (size_t) c.hidden, 0.0f);
        std::vector<uint8_t> live((size_t) D, 0);
        // row 0: candidates A (10, lp -0.1) and B (20, lp -0.3); unary 0 -> scores -0.1/-0.3 (log-softmax over
        // [-0.1, -0.3, none -60] barely renormalizes: none is negligible but present)
        ids[0] = 10;
        ids[1] = 20;
        lp[0] = -0.1f;
        lp[1] = -0.3f;
        none[0] = -60.0f;
        live[0] = 1;
        // row 1: candidates C (30) under slot 0 and D (40) under slot 1, both lp -0.2
        ids[K] = 30;
        ids[K + 1] = 40;
        lp[K] = -0.2f;
        lp[K + 1] = -0.2f;
        none[1] = -60.0f;
        live[1] = 1;
        std::vector<float> child((size_t) D * (size_t) K * (size_t) c.rank, 0.0f);
        std::vector<float> parent((size_t) D * (size_t) S * (size_t) c.rank, 0.0f);
        std::vector<float> unary((size_t) D * (size_t) K, 0.0f);
        SolospecRows rows;
        rows.ids = ids.data();
        rows.lp = lp.data();
        rows.none = none.data();
        rows.hidden = hid.data();
        rows.live = live.data();
        rows.root = 1;
        rows.child = child.data();
        rows.parent_u = parent.data();
        rows.unary_tok = unary.data();
        SolospecTree tree(c, h);
        tree.build(rows);
        // expected (budget = depth + 1 = 5 nodes): node 1 = A (-0.1), node 2 = B (-0.3), node 3 = C under A
        // (cumulative -0.3, tie with B's node cost -0.3: the earlier parent's child wins), node 4 = D under B.
        check(tree.real_nodes() == 5, "five real nodes fill the budget of depth + 1");
        check(tree.tok(1) == 10 && tree.parent(1) == 0, "node 1 = A under the root");
        check(tree.tok(2) == 20 && tree.parent(2) == 0, "node 2 = B under the root");
        check(tree.tok(3) == 30 && tree.parent(3) == 1, "node 3 = C under A");
        check(tree.tok(4) == 40 && tree.parent(4) == 1,
              "node 4 = A's second child (both of A's children beat B's: B's node cost is higher)");
        check(std::fabs(tree.draft_p(1) - tree.reach(1)) < 1e-6f, "draft_p(1) == reach(1) under the root");
        check(near(tree.draft_p(3), tree.reach(3) / tree.reach(1), 1e-6f), "draft_p(3) = reach(3)/reach(1)");
        // with only the root's row live, the walk exhausts the tape and pads the budget with mask sentinels
        SolospecTree tree2(c, h);
        live[1] = 0;
        tree2.build(rows);
        live[1] = 1;
        check(tree2.real_nodes() == 3, "one live row: the root plus its two candidates");
        check(tree2.nodes() == 5 && tree2.tok(3) == c.mask_token && tree2.tok(4) == c.mask_token,
              "the budget tail pads with the mask sentinel");
        check(tree2.parent(3) == (3 - 1) / K && tree2.parent(4) == (4 - 1) / K,
              "the sentinels keep the K-ary heap ancestry");
        check(tree2.reach(3) == 0.0f && tree2.draft_p(4) == 0.0f, "sentinels carry zero reach");
    }

    {   // 8. the accept walk: the reference's {((0,1,3),5), ((0,2,4),6)} example
        std::printf("accept walk\n");
        SolospecConfig c = small_cfg();
        c.depth = 4;
        const SolospecHead h0 = zero_head(c.depth, c.rank, c.hid, c.mh);
        // build the tree root -> {1, 2}; 1 -> {3}; 2 -> {4}: the per-slot T bias picks candidate 3 under slot 0
        // (node 1) and candidate 4 under slot 1 (node 2), so each parent's best child is the one the example needs
        SolospecHead h = h0;
        const int K = c.k, D = c.depth, S = 21;
        h.T[((size_t) 1 * (size_t) S + (size_t) 0) * (size_t) K + 1] = -0.5f;   // slot 0: candidate 3 wins
        h.T[((size_t) 1 * (size_t) S + (size_t) 1) * (size_t) K + 0] = -0.5f;   // slot 1: candidate 4 wins
        std::vector<int32_t> ids((size_t) D * (size_t) K, c.mask_token);
        std::vector<float> lp((size_t) D * (size_t) K, -60.0f);
        std::vector<float> none((size_t) D, -60.0f);
        std::vector<float> hid((size_t) D * (size_t) c.hidden, 0.0f);
        std::vector<uint8_t> live((size_t) D, 0);
        ids[0] = 1; ids[1] = 2;
        lp[0] = -0.1f; lp[1] = -0.3f;
        ids[K] = 3; ids[K + 1] = 4;
        lp[K] = -0.2f; lp[K + 1] = -0.2f;
        live[0] = 1; live[1] = 1;
        std::vector<float> child((size_t) D * (size_t) K * (size_t) c.rank, 0.0f);
        std::vector<float> parent((size_t) D * 21 * (size_t) c.rank, 0.0f);
        std::vector<float> unary((size_t) D * (size_t) K, 0.0f);
        SolospecRows rows;
        rows.ids = ids.data(); rows.lp = lp.data(); rows.none = none.data(); rows.hidden = hid.data();
        rows.live = live.data(); rows.root = 9;
        rows.child = child.data(); rows.parent_u = parent.data(); rows.unary_tok = unary.data();
        SolospecTree tree(c, h);
        tree.build(rows);
        check(tree.real_nodes() == 5 && tree.tok(3) == 3 && tree.parent(3) == 1 && tree.tok(4) == 4 &&
              tree.parent(4) == 2, "the example tree: root, {1,2}, 1->{3}, 2->{4}");
        // branch A: the verifier reads 1, then 3, then predicts 5 (no child holds 5)
        {
            const int32_t ver[5] = {1, 3, 7, 5, 7};   // row u belongs to node u (one argmax per node row)
            int32_t bonus = -1;
            int path[8] = {};
            const int a = tree.accept(ver, &bonus, path);
            check(a == 2 && path[0] == 0 && path[1] == 1 && path[2] == 3, "path (0,1,3)");
            check(bonus == 5, "bonus 5 at the first unmatched node");
        }
        // branch B: the verifier reads 2, then 4, then predicts 6
        {
            const int32_t ver[5] = {2, 7, 4, 7, 6};
            int32_t bonus = -1;
            int path[8] = {};
            const int a = tree.accept(ver, &bonus, path);
            check(a == 2 && path[1] == 2 && path[2] == 4, "path (0,2,4)");
            check(bonus == 6, "bonus 6");
        }
        // no match at the root: bonus = verifier[0]
        {
            const int32_t ver[5] = {42, 0, 0, 0, 0};
            int32_t bonus = -1;
            check(tree.accept(ver, &bonus) == 0 && bonus == 42, "root rejection: bonus == verifier[0]");
        }
    }

    {   // 9. shift: the committed rows drop, the root becomes the bonus
        std::printf("shift\n");
        SolospecConfig c = small_cfg();
        c.depth = 4;
        const SolospecHead h = zero_head(c.depth, c.rank, c.hid, c.mh);
        const int K = c.k, D = c.depth;
        SolospecTree tree(c, h);
        tree.begin(9);
        // fill rows 0..3 with distinct candidate ids
        std::vector<int32_t> ids((size_t) D * (size_t) K);
        std::vector<float> lp((size_t) D * (size_t) K, -0.5f);
        std::vector<float> hid((size_t) D * (size_t) c.hidden, 0.0f);
        std::vector<uint8_t> live((size_t) D, 1);
        for (int d = 0; d < D; ++d) {
            for (int k = 0; k < K; ++k) ids[(size_t) d * (size_t) K + k] = 100 + d * 10 + k;
        }
        for (int d = 0; d < D; ++d) tree.set_row(d, ids.data() + (size_t) d * (size_t) K, lp.data() + (size_t) d * (size_t) K,
                                                  hid.data() + (size_t) d * (size_t) c.hidden, 1);
        tree.shift(2, 77);   // two rows committed
        check(tree.live_rows() == D - 2, "shift leaves depth - committed live rows");
        check(tree.row_ids(0)[0] == 120, "row 0 after the shift is old row 2");
        check(tree.row_ids(3)[0] == c.mask_token, "rows beyond the shifted content hold the mask token");
        // a commit of the whole tree empties it
        tree.shift(D, 78);
        check(tree.live_rows() == 0, "a full commit empties the lattice");
    }

    {   // 10. plan(): the TreePlan16 the engine verifies
        std::printf("plan\n");
        SolospecConfig c = small_cfg();
        c.depth = 4;
        const SolospecHead h = zero_head(c.depth, c.rank, c.hid, c.mh);
        const int K = c.k, D = c.depth;
        std::vector<int32_t> ids((size_t) D * (size_t) K, c.mask_token);
        std::vector<float> lp((size_t) D * (size_t) K, -60.0f);
        std::vector<float> none((size_t) D, -60.0f);
        std::vector<float> hid((size_t) D * (size_t) c.hidden, 0.0f);
        std::vector<uint8_t> live((size_t) D, 0);
        ids[0] = 1; ids[1] = 2;
        lp[0] = -0.1f; lp[1] = -0.3f;
        live[0] = 1;
        std::vector<float> child((size_t) D * (size_t) K * (size_t) c.rank, 0.0f);
        std::vector<float> parent((size_t) D * 21 * (size_t) c.rank, 0.0f);
        std::vector<float> unary((size_t) D * (size_t) K, 0.0f);
        SolospecRows rows;
        rows.ids = ids.data(); rows.lp = lp.data(); rows.none = none.data(); rows.hidden = hid.data();
        rows.live = live.data(); rows.root = 9;
        rows.child = child.data(); rows.parent_u = parent.data(); rows.unary_tok = unary.data();
        SolospecTree tree(c, h);
        tree.build(rows);
        strata::spec::TreePlan16 plan;
        tree.plan(plan);
        check(plan.T == tree.real_nodes(), "plan.T is the real node count");
        check(plan.tok[0] == 9 && plan.parent[0] == -1, "plan root: tok[0] = the root, parent[0] = -1");
        bool anc_ok = true;
        for (int u = 1; u < plan.T; ++u) {
            anc_ok = anc_ok && plan.parent[u] < u && plan.depth[u] == plan.depth[plan.parent[u]] + 1;
            anc_ok = anc_ok && ((plan.anc_mask[u] >> (unsigned) plan.parent[u]) & 1u) == 1u;
        }
        check(anc_ok, "plan ancestry: parent < u, depth follows, anc_mask names the parent");
        bool reach_ok = true;
        for (int u = 1; u < plan.T; ++u) reach_ok = reach_ok && std::fabs(plan.reach[u] - plan.reach[plan.parent[u]] * plan.draft_p[u]) < 1e-6f;
        check(reach_ok, "reach[u] = reach[parent] * draft_p[u]");
    }

    {   // 11. the row lattice (PackedTree.build's extraction)
        std::printf("row lattice\n");
        SolospecConfig c = small_cfg();   // vocab 10, mask 9, k 2
        const float logits[10] = {0.0f, 1.0f, 3.0f, -1.0f, 2.0f, 0.5f, -2.0f, 1.5f, 2.5f, 99.0f};
        int32_t ids[2];
        float lp[2];
        float none = 0.0f;
        strata::spec::solospec_row_lattice(c, logits, ids, lp, &none);
        check(ids[0] == 2 && ids[1] == 8, "top-2 with the mask token (99.0) excluded");
        // lp = logits - logsumexp over the unmasked vocab; none = log(1 - mass of the top 2)
        double lse = 0.0;
        {
            double mx = -1e30;
            for (int v = 0; v < 9; ++v) mx = std::max(mx, (double) logits[v]);
            double s = 0.0;
            for (int v = 0; v < 9; ++v) s += std::exp((double) logits[v] - mx);
            lse = mx + std::log(s);
        }
        check(near(lp[0], (float) ((double) logits[2] - lse), 1e-4f), "lp[0] = logits - logsumexp");
        check(near(lp[1], (float) ((double) logits[8] - lse), 1e-4f), "lp[1]");
        const float mass = std::exp(lp[0]) + std::exp(lp[1]);
        check(near(none, std::log(std::max(1.0f - mass, 1e-7f)), 1e-4f), "none = log(1 - candidate mass)");
    }

    {   // 12. an SSPK pack round-trip
        std::printf("pack\n");
        // a tiny pack: depth 1, k 2, rank 4, hidden 8, vocab 3
        const int D = 1, K = 2, S = 21, R = 4, H = 8, MH = 2, HID = 4, V = 3;
        std::string idx;
        std::vector<uint8_t> all;
        auto f32 = [](const std::vector<float>& v) {
            std::vector<uint8_t> b((size_t) v.size() * 4);
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };
        auto q8 = [](const std::vector<float>& v) {
            std::vector<uint8_t> b;
            const int64_t n = (int64_t) v.size();
            const int64_t blocks = (n + 31) / 32;
            for (int64_t bi = 0; bi < blocks; ++bi) {
                // scale 1.0 as f16 (0x3C00); codes = value + 128
                b.push_back(0x00);
                b.push_back(0x3C);
                for (int i = 0; i < 32; ++i) {
                    const int64_t j = bi * 32 + i;
                    const float x = j < n ? v[(size_t) j] : 0.0f;
                    b.push_back((uint8_t) std::clamp((int) std::lround(x) + 128, 0, 255));
                }
            }
            return b;
        };
        auto emit = [&](const std::string& name, const std::string& dtype, int64_t rows, int64_t cols,
                        const std::vector<float>& v) {
            const std::vector<uint8_t> raw = dtype == "q8_0" ? q8(v) : f32(v);
            char line[256];
            std::snprintf(line, sizeof line, "t %s %s %lld %lld %lld %lld\n", name.c_str(), dtype.c_str(),
                          (long long) rows, (long long) cols, (long long) all.size(), (long long) raw.size());
            idx += line;
            all.insert(all.end(), raw.begin(), raw.end());
        };
        auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };
        emit("T", "f32", D * S, K, zeros((size_t) (D * S * K)));
        emit("log_a", "f32", D, 1, zeros((size_t) D));
        emit("bn", "f32", D, 1, zeros((size_t) D));
        emit("eq", "f32", D, 1, zeros((size_t) D));
        emit("g", "f32", D, R, zeros((size_t) (D * R)));
        emit("gh", "f32", D, R, zeros((size_t) (D * R)));
        emit("M", "f32", R, R, zeros((size_t) (R * R)));
        emit("Wh", "f32", R, H, zeros((size_t) (R * H)));
        emit("Wm", "f32", MH, H, zeros((size_t) (MH * H)));
        emit("cross", "f32", 1, 2 * S, zeros((size_t) (2 * S)));
        emit("ln_h", "f32", R, 1, zeros((size_t) R));
        emit("ln_h_b", "f32", R, 1, zeros((size_t) R));
        emit("mlp1_w", "f32", HID, 147, zeros((size_t) HID * 147));
        emit("mlp1_b", "f32", HID, 1, zeros((size_t) HID));
        emit("mlp2_w", "f32", 22, HID, zeros((size_t) (22 * HID)));
        emit("mlp2_b", "f32", 22, 1, zeros((size_t) 22));
        // the projected tables: ss_child as q8_0 with distinct values per row, ss_parent q8_0, ss_unary f32
        std::vector<float> child_tab((size_t) V * (size_t) R);
        for (int v = 0; v < V; ++v) {
            for (int r = 0; r < R; ++r) child_tab[(size_t) v * (size_t) R + r] = (float) (v * 10 + r);
        }
        std::vector<float> parent_tab((size_t) V * (size_t) R, 1.0f);
        std::vector<float> unary_tab((size_t) V, 0.0f);
        unary_tab[2] = 0.75f;
        emit("ss_child", "q8_0", V, R, child_tab);
        emit("ss_parent", "q8_0", V, R, parent_tab);
        emit("ss_unary", "f32", V, 1, unary_tab);
        idx += "cfg hidden 8\ncfg depth 1\ncfg k 2\ncfg rank 4\ncfg hid 4\ncfg mh 2\ncfg vocab 3\ncfg mask_token 2\n";
        // assemble the file
        std::vector<uint8_t> file;
        const uint32_t index_len = (uint32_t) idx.size();
        file.push_back((uint8_t) 'S');
        file.push_back((uint8_t) 'S');
        file.push_back((uint8_t) 'P');
        file.push_back((uint8_t) 'K');
        file.push_back(1);
        file.push_back(0);
        file.push_back(0);
        file.push_back(0);
        file.push_back((uint8_t) (index_len & 0xff));
        file.push_back((uint8_t) ((index_len >> 8) & 0xff));
        file.push_back((uint8_t) ((index_len >> 16) & 0xff));
        file.push_back((uint8_t) ((index_len >> 24) & 0xff));
        file.insert(file.end(), idx.begin(), idx.end());
        file.insert(file.end(), all.begin(), all.end());
        // the fixture lives in the platform temp directory under a unique name: parallel ctest instances and
        // repeated runs must not share one file (a shared path races the truncation check below); removed at the
        // end of the block, so the run leaves no trace behind
        const std::string path = (std::filesystem::temp_directory_path() /
                                  ("strata_solospec_test_pack_" + std::to_string(std::random_device{}()) + "_" +
                                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                                   ".sspk")).string();
        std::FILE* f = std::fopen(path.c_str(), "wb");
        check(f != nullptr, "the test pack opens for writing");
        if (f != nullptr) {
            std::fwrite(file.data(), 1, file.size(), f);
            std::fclose(f);
        }
        SspkPack pack;
        std::string err;
        check(pack.load(path, err), "the pack loads");
        if (!err.empty()) std::printf("    (load error: %s)\n", err.c_str());
        check(pack.config.hidden == 8 && pack.config.depth == 1 && pack.config.k == 2 && pack.config.rank == 4 &&
              pack.config.vocab == 3 && pack.config.mask_token == 2, "the pack's config lands in SolospecConfig");
        check(pack.head() != nullptr, "the head decodes");
        check(pack.tensor("ss_child") != nullptr && pack.data(*pack.tensor("ss_child")).size() == (size_t) (V * R),
              "q8_0 decodes to the right count");
        if (pack.tensor("ss_child") != nullptr) {
            const std::vector<float>& tab = pack.data(*pack.tensor("ss_child"));
            check(near(tab[2 * R + 3], 23.0f, 1e-3f), "q8_0 round-trip ((code - 128) * scale)");
        }
        const int32_t toks[2] = {2, 0};
        float rows_out[2 * 4];
        pack.gather_child(toks, 2, rows_out);
        check(near(rows_out[3], 23.0f, 1e-3f) && near(rows_out[4], 0.0f, 1e-3f), "gather_child pulls the token's rows");
        float un[2];
        pack.gather_unary(toks, 2, un);
        check(near(un[0], 0.75f, 1e-6f), "gather_unary");
        // a truncated pack fails with a named error (the cut is the in-memory file's first half: no read-back)
        {
            std::vector<uint8_t> half(file.begin(), file.begin() + (std::ptrdiff_t) (file.size() / 2));
            std::FILE* fw = std::fopen(path.c_str(), "wb");
            if (fw != nullptr) {
                std::fwrite(half.data(), 1, half.size(), fw);
                std::fclose(fw);
            }
        }
        SspkPack pack2;
        std::string err2;
        check(!pack2.load(path, err2), "a cut-short pack refuses to load");
        // a failed load leaves the pack inert (no tensors, no head): a half-parsed pack must not hand out
        // tensor() pointers whose blobs were never decoded (the parallel-run SIGSEGV root cause)
        check(pack2.tensors().empty() && pack2.head() == nullptr, "a failed load leaves the pack inert");
        // the fixture leaves no trace behind (even the truncated copy is gone)
        std::error_code rm;
        std::filesystem::remove(path, rm);
    }


    {   // 13. the drafter: the MTP's top-4 becomes a verify tree (no pack: the raw log-p scorer)
        std::printf("drafter\n");
        using strata::spec::SolospecDrafter;
        SolospecDrafter ss;
        std::string err;
        check(ss.load("", 7, 9, err), "the raw scorer loads without a pack");
        ss.set_mode(SolospecDrafter::Mode::OnePass);
        check(ss.tree_mode() && !ss.has_pack(), "one-pass mode, no pack");
        // 3 steps of top-4: step 0 is the clear leader, steps 1-2 carry one strong candidate each
        const int32_t toks[3][4] = {{11, 12, 13, 14}, {21, 22, 23, 24}, {31, 32, 33, 34}};
        const float ps[3][4] = {{0.7f, 0.2f, 0.07f, 0.03f}, {0.5f, 0.3f, 0.15f, 0.05f}, {0.6f, 0.25f, 0.1f, 0.05f}};
        strata::spec::TreePlan plan;
        int32_t drafts[8];
        float probs[8];
        int n_drafts = -1;
        check(ss.draft_tree(3, 5, &toks[0][0], &ps[0][0], 4, (int) strata::spec::TreePlan::kMaxT, plan,
                            drafts, probs, &n_drafts, err), "the tree round builds");
        check(plan.T >= 2 && plan.tok[0] == 5 && plan.parent[0] == -1, "the plan hangs off the anchor");
        check(plan.tok[1] == 11 && plan.reach[1] > 0.5f, "the best step-0 candidate leads the tree");
        check(n_drafts == 3 && drafts[0] == 11 && near(probs[0], 0.7f), "the linear fallback echoes the source's picks");
        // the best-first order is greedy on the cumulative cost: the leader, then its continuation (21 at
        // -log 0.7 - log 0.5 = 1.05 < the runner-up's -log 0.2 = 1.61); 22 (0.7 * 0.3) and 31 (0.35 * 0.6) tie
        // exactly at 1.56 and the earlier parent's entry goes first; the runner-up (12) follows
        check(plan.T >= 3 && plan.tok[2] == 21 && plan.parent[2] == 1, "the leader's continuation follows");
        check(plan.T >= 4 && plan.tok[3] == 22 && plan.parent[3] == 1, "the cost tie goes to the earlier parent's child");
        check(plan.T >= 5 && plan.tok[4] == 31 && plan.parent[4] == 2, "the tie's other side next");
        check(plan.T >= 6 && plan.tok[5] == 12 && plan.parent[5] == 0, "the runner-up branches off the root");
        ss.note_round(plan.T - 1, 2, 3, 0);
        check(ss.stats().rounds == 1 && ss.stats().proposed == plan.T - 1 && ss.stats().accepted == 2,
              "the round counters land in stats");
        // a degenerate source (all mass on one candidate per step) gives a linear chain
        const int32_t toks2[3][4] = {{41, 0, 0, 0}, {42, 0, 0, 0}, {43, 0, 0, 0}};
        const float ps2[3][4] = {{1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}};
        strata::spec::TreePlan plan2;
        check(ss.draft_tree(3, 5, &toks2[0][0], &ps2[0][0], 4, (int) strata::spec::TreePlan::kMaxT, plan2,
                            nullptr, nullptr, nullptr, err), "the degenerate round builds");
        check(plan2.parent[1] == 0 && plan2.parent[2] == 1 && plan2.parent[3] == 2,
              "one strong candidate per step: a linear chain first");
        check(plan2.tok[1] == 41 && plan2.tok[2] == 42 && plan2.tok[3] == 43, "the chain is the source's picks");
        // the zero-probability padding candidates are real lattice entries: the budget fills past the chain
        check(plan2.T == (int) strata::spec::TreePlan::kMaxT && plan2.reach[4] < 1e-6f,
              "the budget fills through the padding candidates' tiny reach");
        ss.reset();
        check(ss.stats().rounds == 0, "reset clears the stats");
    }

    std::printf(g_fail == 0 ? "ALL OK\n" : "FAILURES: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
