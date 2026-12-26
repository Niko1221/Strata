// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/cuda/core_spec_tree_cuda_test.cpp - Real-GPU parity verification for core
// hybrid tree speculative decoding kernels across Volta (sm_70) and Ampere+ (sm_86..sm_120):
//   1. `sample_tokens_tree`: depth-keyed exact multi-child sampling with `tree_penalty_rows`
//      vs sequential T=1 `sample_tokens` (100% bit-identical along every root-to-leaf path!).
//   2. `sample_tokens_tree`: exact Leviathan stochastic tree rejection sampling against GPU
//      `sample_tokens_spec` reference (accept + normalized residual reject).
//   3. `gdn_conv_l2_tree` + `gdn_tree_wy_norm` + `gdn_tree_commit_layers` at T=16
//      (using `pack_tree16_dfs_ops`, stack<=3) vs FP64 sequential oracle.
//   4. `qsa_tree_compact_kv_layers` (FP16 + INT8) + `tap_tree_compact` (R_ compaction)
//      on non-linear winning path [0, 2, 5, 9].
//   5. `mtp_top4_prob` (64-CTA 2-stage kernel) vs exact CPU top-4 + softmax reference.

#include "strata/core/spec_prob.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/spec/core_spec_tree.hpp"
#include "strata/spec/ubtree.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels;
using namespace strata::spec;

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_sample_tokens_tree_exact_and_leviathan() {
    constexpr int T = 12;
    constexpr int V = 8192;
    constexpr int H = 8;
    constexpr uint64_t kSeed = 0x51A7A2026ULL;
    constexpr uint64_t kPos0 = 1337;

    // Build a 12-node branched tree with depth 0..4
    const int32_t par[T] = {-1, 0, 0, 1, 2, 2, 3, 5, 1, 5, 7, 4};
    TreePlan16 tree{};
    tree.T = T;
    for (int u = 0; u < T; ++u) {
        tree.tok[u] = 100 + u * 17;
        tree.parent[u] = par[u];
        tree.depth[u] = (par[u] < 0) ? 0 : (tree.depth[par[u]] + 1);
        tree.anc_mask[u] = (par[u] < 0) ? 0u : (tree.anc_mask[par[u]] | (1u << par[u]));
    }
    const int32_t consumed[5] = {10, 20, 100, 117, 134};

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> h_logits((size_t) T * V);
    for (float& x : h_logits) x = nd(rng);
    // Boost a few tokens per row so top-k/top-p is well-conditioned
    for (int u = 0; u < T; ++u) {
        h_logits[(size_t) u * V + 50 + u] = 8.5f;
        h_logits[(size_t) u * V + 100 + u] = 8.1f;
        h_logits[(size_t) u * V + 150 + u] = 7.8f;
        h_logits[(size_t) u * V + 200 + u] = 7.4f;
    }

    std::vector<int32_t> h_hist((size_t) T * H);
    tree_penalty_rows(consumed, 5, tree, T, H, h_hist.data());

    float* d_logits = nullptr;
    int32_t *d_hist = nullptr, *d_depth = nullptr, *d_drawn = nullptr, *d_qidx = nullptr, *d_out = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "malloc logits");
    ck(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)), "malloc hist");
    ck(cudaMalloc(&d_depth, T * sizeof(int32_t)), "malloc depth");
    ck(cudaMalloc(&d_drawn, T * sizeof(int32_t)), "malloc drawn");
    ck(cudaMalloc(&d_qidx, T * sizeof(int32_t)), "malloc qidx");
    ck(cudaMalloc(&d_out, T * sizeof(int32_t)), "malloc out");
    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy logits");
    ck(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy hist");

    int32_t h_depth[T], h_drawn[T], h_qidx[T];
    for (int u = 0; u < T; ++u) { h_depth[u] = tree.depth[u]; h_drawn[u] = -1; h_qidx[u] = -1; }
    ck(cudaMemcpy(d_depth, h_depth, sizeof h_depth, cudaMemcpyHostToDevice), "copy depth");
    ck(cudaMemcpy(d_drawn, h_drawn, sizeof h_drawn, cudaMemcpyHostToDevice), "copy drawn");
    ck(cudaMemcpy(d_qidx, h_qidx, sizeof h_qidx, cudaMemcpyHostToDevice), "copy qidx");

    SamplerParams sp{};
    sp.top_k = 20;
    sp.top_p = 0.92f;
    sp.min_p = 0.05f;
    sp.temperature = 0.85f;
    sp.penalty_last_n = H;
    sp.penalty_repeat = 1.15f;
    sp.penalty_freq = 0.1f;
    sp.penalty_present = 0.2f;
    sp.seed = kSeed;
    sp.counter = kPos0;
    sp.greedy = false;

    // 1) Multi-child exact tree sampling (`drawn == -1`) must match sequential T=1 `sample_tokens` BIT-IDENTICALLY!
    const bool ok_tree = sample_tokens_tree(d_logits, T, V, d_hist, H, sp, d_depth, d_drawn, d_qidx, nullptr, 0, d_out, nullptr);
    check(ok_tree, "sample_tokens_tree (multi-child) launched");
    int32_t got_tree[T] = {};
    ck(cudaMemcpy(got_tree, d_out, sizeof got_tree, cudaMemcpyDeviceToHost), "copy out tree");

    for (int u = 0; u < T; ++u) {
        SamplerParams sp1 = sp;
        sp1.counter = kPos0 + (uint64_t) tree.depth[u];
        int32_t got1 = -1;
        sample_tokens(d_logits + (size_t) u * V, 1, V, d_hist + (size_t) u * H, H, sp1, d_out, nullptr);
        ck(cudaMemcpy(&got1, d_out, sizeof got1, cudaMemcpyDeviceToHost), "copy out seq");
        check(got_tree[u] == got1, "sample_tokens_tree multi-child matches T=1 sample_tokens bit-for-bit");
    }

    // 2) Leviathan rejection sampling on nodes 0 and 2 (accept + residual reject) vs `sample_tokens_spec` parity!
    constexpr int n_q = 2;
    std::vector<int32_t> h_qbuf((size_t) n_q * strata::core::kSpecQStride, -1);
    auto fill_q = [&](int row, int32_t t0, float p0, int32_t t1, float p1) {
        int32_t* qid = h_qbuf.data() + (size_t) row * strata::core::kSpecQStride;
        float* qpr = reinterpret_cast<float*>(qid + strata::core::kSpecQEntries);
        for (int i = 0; i < strata::core::kSpecQEntries; ++i) { qid[i] = -1; qpr[i] = 0.0f; }
        qid[0] = t0; qpr[0] = p0;
        qid[1] = t1; qpr[1] = p1;
    };
    fill_q(0, 50, 0.70f, 100, 0.30f);  // high-prob draft on node 0
    fill_q(1, 7777, 0.99f, 52, 0.01f); // terrible draft on node 2 -> forces residual reject!
    h_drawn[0] = 50;   h_qidx[0] = 0;
    h_drawn[2] = 7777; h_qidx[2] = 1;

    int32_t* d_qbuf = nullptr;
    ck(cudaMalloc(&d_qbuf, h_qbuf.size() * sizeof(int32_t)), "malloc qbuf");
    ck(cudaMemcpy(d_qbuf, h_qbuf.data(), h_qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy qbuf");
    ck(cudaMemcpy(d_drawn, h_drawn, sizeof h_drawn, cudaMemcpyHostToDevice), "copy drawn2");
    ck(cudaMemcpy(d_qidx, h_qidx, sizeof h_qidx, cudaMemcpyHostToDevice), "copy qidx2");

    const bool ok_lev = sample_tokens_tree(d_logits, T, V, d_hist, H, sp, d_depth, d_drawn, d_qidx, d_qbuf, n_q, d_out, nullptr);
    check(ok_lev, "sample_tokens_tree (leviathan) launched");
    int32_t got_lev[T] = {};
    ck(cudaMemcpy(got_lev, d_out, sizeof got_lev, cudaMemcpyDeviceToHost), "copy out lev");

    // Verify node 0 & node 2 against 2-row linear `sample_tokens_spec` with exact same counter = kPos0 + depth[u]!
    int32_t* d_dtok1 = nullptr;
    ck(cudaMalloc(&d_dtok1, 2 * sizeof(int32_t)), "malloc dtok1");
    for (int test_u : {0, 2}) {
        const int qi = h_qidx[test_u];
        const int32_t dtok_h[1] = {h_drawn[test_u]};
        ck(cudaMemcpy(d_dtok1, dtok_h, sizeof dtok_h, cudaMemcpyHostToDevice), "copy dtok1");
        // Build a 2-row buffer where row 0 is test_u
        SamplerParams sp_ref = sp;
        sp_ref.counter = kPos0 + (uint64_t) tree.depth[test_u];
        int32_t ref_out[2] = {-1, -1};
        const bool ok_ref = sample_tokens_spec(
            d_logits + (size_t) test_u * V, 2, V, d_hist + (size_t) test_u * H, H, sp_ref,
            d_dtok1, d_qbuf + (size_t) qi * strata::core::kSpecQStride, 1, d_out, nullptr);
        check(ok_ref, "reference sample_tokens_spec launched");
        ck(cudaMemcpy(ref_out, d_out, sizeof ref_out, cudaMemcpyDeviceToHost), "copy ref out");
        check(got_lev[test_u] == ref_out[0], "sample_tokens_tree leviathan matches sample_tokens_spec bit-for-bit");
        if (test_u == 2) check(got_lev[2] != 7777, "impossible draft rejected via residual");
    }
    // Non-drawn nodes must still equal got_tree[u] bit-for-bit!
    for (int u = 0; u < T; ++u) {
        if (u != 0 && u != 2) check(got_lev[u] == got_tree[u], "non-drawn sibling identical to T=1");
    }

    cudaFree(d_dtok1); cudaFree(d_qbuf);
    cudaFree(d_logits); cudaFree(d_hist); cudaFree(d_depth); cudaFree(d_drawn); cudaFree(d_qidx); cudaFree(d_out);
    std::printf("PASS test_sample_tokens_tree_exact_and_leviathan\n");
}

void test_gdn_tree16_and_commit() {
    constexpr int S = 128;
    constexpr int HK = 2, HV = 4;
    constexpr int C = 2 * S * HK + S * HV;
    constexpr int VDIM = S * HV;
    constexpr int T = 16;
    constexpr float EPS = 1e-6f;

    // 16-node multi-branch tree exercising stack depth <= 3 in pack_tree16_dfs_ops
    const int32_t par[T] = {-1, 0, 0, 1, 2, 2, 3, 5, 1, 5, 7, 4, 6, 8, 9, 10};
    int32_t dfs_ops[TreePlan16::kMaxT] = {};
    const int sp_max = pack_tree16_dfs_ops(par, T, dfs_ops);
    check(sp_max <= 3, "T=16 heavy-child-last DFS stack <= 3");

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    std::vector<float> h_state((size_t) S * HV * S), h_hist((size_t) C * 3), h_qkv((size_t) T * C);
    std::vector<float> h_w((size_t) C * 4), h_gate((size_t) T * HV), h_beta((size_t) T * HV);
    std::vector<float> h_z((size_t) T * VDIM), h_gam(S, 1.0f);
    for (auto& x : h_state) x = ud(rng) * 0.2f;
    for (auto& x : h_hist) x = ud(rng);
    for (auto& x : h_qkv) x = ud(rng);
    for (auto& x : h_w) x = ud(rng);
    for (auto& x : h_gate) x = -0.5f + ud(rng);
    for (auto& x : h_beta) x = 0.5f + ud(rng);
    for (auto& x : h_z) x = ud(rng);

    // Build device buffers
    float *d_state, *d_qkv, *d_w, *d_h, *d_gate, *d_beta, *d_z, *d_gam, *d_y;
    int32_t *d_par, *d_tc;
    uint32_t* d_anc;
    const size_t state_floats = (size_t) S * HV * S + (size_t) C * 3;
    std::vector<float> h_state_full(state_floats);
    std::copy(h_state.begin(), h_state.end(), h_state_full.begin());
    std::copy(h_hist.begin(), h_hist.end(), h_state_full.begin() + (size_t) S * HV * S);

    ck(cudaMalloc(&d_state, state_floats * sizeof(float)), "malloc state");
    ck(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)), "malloc qkv");
    ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
    ck(cudaMalloc(&d_h, h_qkv.size() * sizeof(float)), "malloc h");
    ck(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)), "malloc gate");
    ck(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)), "malloc beta");
    ck(cudaMalloc(&d_z, h_z.size() * sizeof(float)), "malloc z");
    ck(cudaMalloc(&d_gam, S * sizeof(float)), "malloc gam");
    ck(cudaMalloc(&d_y, h_z.size() * sizeof(float)), "malloc y");
    ck(cudaMalloc(&d_par, 2 * TreePlan16::kMaxT * sizeof(int32_t)), "malloc par");
    ck(cudaMalloc(&d_anc, TreePlan16::kMaxT * sizeof(uint32_t)), "malloc anc");
    ck(cudaMalloc(&d_tc, 64 * sizeof(int32_t)), "malloc tc");

    ck(cudaMemcpy(d_state, h_state_full.data(), state_floats * sizeof(float), cudaMemcpyHostToDevice), "cp state");
    ck(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "cp qkv");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cp w");
    ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "cp gate");
    ck(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice), "cp beta");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice), "cp z");
    ck(cudaMemcpy(d_gam, h_gam.data(), S * sizeof(float), cudaMemcpyHostToDevice), "cp gam");
    int32_t h_par_both[2 * TreePlan16::kMaxT] = {};
    for (int i = 0; i < T; ++i) h_par_both[i] = par[i];
    for (int i = 0; i < TreePlan16::kMaxT; ++i) h_par_both[TreePlan16::kMaxT + i] = dfs_ops[i];
    ck(cudaMemcpy(d_par, h_par_both, sizeof h_par_both, cudaMemcpyHostToDevice), "cp par");

    gdn_conv_l2_tree(d_state + (size_t) S * HV * S, d_qkv, d_w, d_h, C, 2 * HK, EPS, T, d_par, nullptr);
    gdn_tree_wy_norm(d_state, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y, HK, HV, T, d_par, d_anc, nullptr,
                     nullptr, d_par + TreePlan16::kMaxT);
    ck(cudaDeviceSynchronize(), "sync gdn verify");

    // Verify state is strictly read-only after verify
    std::vector<float> h_state_after(state_floats);
    ck(cudaMemcpy(h_state_after.data(), d_state, state_floats * sizeof(float), cudaMemcpyDeviceToHost), "cp state after");
    check(h_state_after == h_state_full, "gdn_tree_wy_norm leaves state strictly read-only");

    // Verify y and post-commit state along non-linear winning path [0, 2, 5, 7, 10, 15]
    std::vector<float> h_h(h_qkv.size()), h_y(h_z.size());
    ck(cudaMemcpy(h_h.data(), d_h, h_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp h");
    ck(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp y");

    const int32_t win_path[6] = {0, 2, 5, 7, 10, 15};
    int32_t h_tc[64] = {};
    h_tc[0] = 6; h_tc[1] = 0;
    for (int i = 0; i < 6; ++i) h_tc[2 + i] = win_path[i];
    ck(cudaMemcpy(d_tc, h_tc, sizeof h_tc, cudaMemcpyHostToDevice), "cp tc");
    gdn_tree_commit_layers(d_state, (int64_t) state_floats, (int64_t) S * HV * S,
                           d_qkv, (int64_t) T * C, d_h, (int64_t) T * C,
                           d_gate, d_beta, (int64_t) T * HV, C, HK, HV, 1, d_tc, nullptr);
    ck(cudaDeviceSynchronize(), "sync gdn commit");

    std::vector<float> h_state_com(state_floats);
    ck(cudaMemcpy(h_state_com.data(), d_state, state_floats * sizeof(float), cudaMemcpyDeviceToHost), "cp state com");

    // FP64 reference along winning path
    double max_y_err = 0.0, max_s_err = 0.0;
    const double inv_s = 1.0 / std::sqrt((double) S);
    for (int head = 0; head < HV; ++head) {
        const int qh = STRATA_GDN_QH(head, HK, HV);
        std::vector<double> Scur(S * S, 0.0);
        for (int r = 0; r < S; ++r)
            for (int c = 0; c < S; ++c)
                Scur[r * S + c] = (double) h_state[((size_t) r * HV + head) * S + c];
        for (int k = 0; k < 6; ++k) {
            const int u = win_path[k];
            const double g = std::exp((double) h_gate[(size_t) u * HV + head]);
            const double b = (double) h_beta[(size_t) u * HV + head];
            const float* hu = h_h.data() + (size_t) u * C;
            double kv[S] = {};
            for (int r = 0; r < S; ++r)
                for (int c = 0; c < S; ++c)
                    kv[c] += Scur[r * S + c] * (double) hu[S * HK + qh * S + r];
            double delta[S];
            for (int c = 0; c < S; ++c) delta[c] = b * ((double) hu[2 * S * HK + head * S + c] - g * kv[c]);
            for (int r = 0; r < S; ++r)
                for (int c = 0; c < S; ++c)
                    Scur[r * S + c] = g * Scur[r * S + c] + (double) hu[S * HK + qh * S + r] * delta[c];
            double o[S] = {}, ss = 0.0;
            for (int r = 0; r < S; ++r)
                for (int c = 0; c < S; ++c)
                    o[c] += Scur[r * S + c] * (double) hu[qh * S + r];
            for (int c = 0; c < S; ++c) { o[c] *= inv_s; ss += o[c] * o[c]; }
            const double scale = 1.0 / std::sqrt(ss / (double) S + (double) EPS);
            for (int c = 0; c < S; ++c) {
                const double zz = (double) h_z[(size_t) u * VDIM + head * S + c];
                const double yref = o[c] * scale * (double) h_gam[c] / (1.0 + std::exp(-zz));
                max_y_err = std::max(max_y_err, std::abs((double) h_y[(size_t) u * VDIM + head * S + c] - yref));
            }
        }
        for (int r = 0; r < S; ++r)
            for (int c = 0; c < S; ++c)
                max_s_err = std::max(max_s_err, std::abs((double) h_state_com[((size_t) r * HV + head) * S + c] - Scur[r * S + c]));
    }
    std::printf("  GDN T=16 DFS+commit: max_y_err=%.2e max_s_err=%.2e\n", max_y_err, max_s_err);
    check(max_y_err < 2e-5 && max_s_err < 2e-5, "GDN T=16 verify+commit matches FP64 reference");

    cudaFree(d_state); cudaFree(d_qkv); cudaFree(d_w); cudaFree(d_h); cudaFree(d_gate);
    cudaFree(d_beta); cudaFree(d_z); cudaFree(d_gam); cudaFree(d_y); cudaFree(d_par); cudaFree(d_anc); cudaFree(d_tc);
    std::printf("PASS test_gdn_tree16_and_commit\n");
}

void test_qsa_kv_int8_fp16_and_tap_compact() {
    // Verify in-place QSA INT8 & FP16 KV compaction + R_ tap compaction on non-linear path [0, 2, 5, 9]
    QsaShapes s{};
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 16;
    constexpr int n_pages = 4;
    constexpr int32_t pos0 = 13; // straddles page boundary 16!
    const int32_t path[4] = {0, 2, 5, 9};

    const int groups = (int) (s.head_dim / 64);
    const size_t total_rows = (size_t) n_pages * (size_t) s.n_head_kv * (size_t) s.page_size;
    std::vector<uint16_t> h_kp(total_rows * (size_t) s.head_dim), h_vp(total_rows * (size_t) s.head_dim);
    std::vector<int8_t> h_kq(total_rows * (size_t) s.head_dim), h_vq(total_rows * (size_t) s.head_dim);
    std::vector<uint16_t> h_ks(total_rows * (size_t) groups), h_vs(total_rows * (size_t) groups);
    for (size_t i = 0; i < h_kp.size(); ++i) {
        h_kp[i] = (uint16_t) ((i * 73 + 11) & 0xffffu);
        h_vp[i] = (uint16_t) ((i * 97 + 29) & 0xffffu);
        h_kq[i] = (int8_t) ((i * 31 + 5) & 0x7f);
        h_vq[i] = (int8_t) ((i * 41 + 9) & 0x7f);
    }
    for (size_t i = 0; i < h_ks.size(); ++i) {
        h_ks[i] = (uint16_t) ((i * 19 + 3) & 0xffffu);
        h_vs[i] = (uint16_t) ((i * 23 + 7) & 0xffffu);
    }
    const int32_t h_pt[n_pages] = {2, 0, 3, 1}; // scrambled physical pages!
    int32_t h_tc[64] = {};
    h_tc[0] = 4; h_tc[1] = pos0;
    for (int i = 0; i < 4; ++i) h_tc[2 + i] = path[i];

    uint16_t *d_kp, *d_vp, *d_ks, *d_vs;
    int8_t *d_kq, *d_vq;
    int32_t *d_pt, *d_tc;
    ck(cudaMalloc(&d_kp, h_kp.size() * 2), "kp"); ck(cudaMalloc(&d_vp, h_vp.size() * 2), "vp");
    ck(cudaMalloc(&d_kq, h_kq.size()), "kq");     ck(cudaMalloc(&d_vq, h_vq.size()), "vq");
    ck(cudaMalloc(&d_ks, h_ks.size() * 2), "ks"); ck(cudaMalloc(&d_vs, h_vs.size() * 2), "vs");
    ck(cudaMalloc(&d_pt, sizeof h_pt), "pt");     ck(cudaMalloc(&d_tc, sizeof h_tc), "tc");
    ck(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * 2, cudaMemcpyHostToDevice), "cp kp");
    ck(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * 2, cudaMemcpyHostToDevice), "cp vp");
    ck(cudaMemcpy(d_kq, h_kq.data(), h_kq.size(), cudaMemcpyHostToDevice), "cp kq");
    ck(cudaMemcpy(d_vq, h_vq.data(), h_vq.size(), cudaMemcpyHostToDevice), "cp vq");
    ck(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice), "cp ks");
    ck(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice), "cp vs");
    ck(cudaMemcpy(d_pt, h_pt, sizeof h_pt, cudaMemcpyHostToDevice), "cp pt");
    ck(cudaMemcpy(d_tc, h_tc, sizeof h_tc, cudaMemcpyHostToDevice), "cp tc");

    QsaTreeKvLayers kvl{};
    // Layer 0 = FP16 (mode 0), Layer 1 = INT8 (mode 1)
    kvl.k_pool[0] = d_kp; kvl.v_pool[0] = d_vp; kvl.page_table[0] = d_pt; kvl.mode[0] = 0;
    kvl.k_q[1] = d_kq; kvl.v_q[1] = d_vq; kvl.k_scale[1] = d_ks; kvl.v_scale[1] = d_vs; kvl.page_table[1] = d_pt; kvl.mode[1] = 1;
    qsa_tree_compact_kv_layers(kvl, 2, s, d_tc, nullptr);
    ck(cudaDeviceSynchronize(), "sync qsa compact");

    std::vector<uint16_t> out_kp(h_kp.size()), out_vp(h_vp.size()), out_ks(h_ks.size()), out_vs(h_vs.size());
    std::vector<int8_t> out_kq(h_kq.size()), out_vq(h_vq.size());
    ck(cudaMemcpy(out_kp.data(), d_kp, h_kp.size() * 2, cudaMemcpyDeviceToHost), "d2h kp");
    ck(cudaMemcpy(out_vp.data(), d_vp, h_vp.size() * 2, cudaMemcpyDeviceToHost), "d2h vp");
    ck(cudaMemcpy(out_kq.data(), d_kq, h_kq.size(), cudaMemcpyDeviceToHost), "d2h kq");
    ck(cudaMemcpy(out_vq.data(), d_vq, h_vq.size(), cudaMemcpyDeviceToHost), "d2h vq");
    ck(cudaMemcpy(out_ks.data(), d_ks, h_ks.size() * 2, cudaMemcpyDeviceToHost), "d2h ks");
    ck(cudaMemcpy(out_vs.data(), d_vs, h_vs.size() * 2, cudaMemcpyDeviceToHost), "d2h vs");

    for (int k = 0; k < 4; ++k) {
        const int p_src = pos0 + path[k], p_dst = pos0 + k;
        const int pg_s = h_pt[p_src / s.page_size], pg_d = h_pt[p_dst / s.page_size];
        for (int h = 0; h < (int) s.n_head_kv; ++h) {
            const size_t rs = ((size_t) pg_s * (size_t) s.n_head_kv + (size_t) h) * (size_t) s.page_size + (size_t) (p_src % s.page_size);
            const size_t rd = ((size_t) pg_d * (size_t) s.n_head_kv + (size_t) h) * (size_t) s.page_size + (size_t) (p_dst % s.page_size);
            for (int i = 0; i < (int) s.head_dim; ++i) {
                check(out_kp[rd * (size_t) s.head_dim + i] == h_kp[rs * (size_t) s.head_dim + i], "FP16 K exact");
                check(out_vp[rd * (size_t) s.head_dim + i] == h_vp[rs * (size_t) s.head_dim + i], "FP16 V exact");
                check(out_kq[rd * (size_t) s.head_dim + i] == h_kq[rs * (size_t) s.head_dim + i], "INT8 K exact");
                check(out_vq[rd * (size_t) s.head_dim + i] == h_vq[rs * (size_t) s.head_dim + i], "INT8 V exact");
            }
            for (int g = 0; g < groups; ++g) {
                check(out_ks[rd * (size_t) groups + g] == h_ks[rs * (size_t) groups + g], "INT8 K scale exact");
                check(out_vs[rd * (size_t) groups + g] == h_vs[rs * (size_t) groups + g], "INT8 V scale exact");
            }
        }
    }

    // Verify `tap_tree_compact` (used for `R_` compaction before MTP draft)
    constexpr int64_t row_f = 1024;
    std::vector<float> h_R((size_t) 12 * row_f);
    for (size_t i = 0; i < h_R.size(); ++i) h_R[i] = (float) i * 0.25f;
    float* d_R = nullptr;
    ck(cudaMalloc(&d_R, h_R.size() * sizeof(float)), "R");
    ck(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice), "cp R");
    tap_tree_compact(d_R, row_f, d_tc, nullptr);
    ck(cudaDeviceSynchronize(), "sync tap");
    std::vector<float> out_R(h_R.size());
    ck(cudaMemcpy(out_R.data(), d_R, h_R.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h R");
    for (int k = 0; k < 4; ++k) {
        for (int64_t j = 0; j < row_f; ++j) {
            check(out_R[(size_t) k * row_f + j] == h_R[(size_t) path[k] * row_f + j], "R_ compaction bitwise exact");
        }
    }

    cudaFree(d_R); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_kq); cudaFree(d_vq);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_pt); cudaFree(d_tc);
    std::printf("PASS test_qsa_kv_int8_fp16_and_tap_compact\n");
}

void test_mtp_top4_prob_64cta() {
    constexpr int V = 32768;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_lg(V);
    for (float& x : h_lg) x = nd(rng);
    h_lg[1234] = 11.2f;
    h_lg[9876] = 10.6f;
    h_lg[22222] = 9.9f;
    h_lg[42] = 9.3f;

    float* d_lg = nullptr;
    int32_t* d_t4 = nullptr;
    float* d_p4 = nullptr;
    void* d_scr = nullptr;
    ck(cudaMalloc(&d_lg, V * sizeof(float)), "lg");
    ck(cudaMalloc(&d_t4, 4 * sizeof(int32_t)), "t4");
    ck(cudaMalloc(&d_p4, 4 * sizeof(float)), "p4");
    ck(cudaMalloc(&d_scr, kMtpTop4ScratchBytes), "scr");
    ck(cudaMemcpy(d_lg, h_lg.data(), V * sizeof(float), cudaMemcpyHostToDevice), "cp lg");

    mtp_top4_prob(d_lg, V, nullptr, d_t4, d_p4, nullptr, d_scr);
    ck(cudaDeviceSynchronize(), "sync top4");
    int32_t got_t[4] = {};
    float got_p[4] = {};
    ck(cudaMemcpy(got_t, d_t4, sizeof got_t, cudaMemcpyDeviceToHost), "d2h t4");
    ck(cudaMemcpy(got_p, d_p4, sizeof got_p, cudaMemcpyDeviceToHost), "d2h p4");

    check(got_t[0] == 1234 && got_t[1] == 9876 && got_t[2] == 22222 && got_t[3] == 42, "mtp_top4_prob exact top-4 ids");
    double z = 0.0;
    for (float x : h_lg) z += std::exp((double) x - 11.2);
    const double exp_p[4] = {1.0 / z, std::exp(10.6 - 11.2) / z, std::exp(9.9 - 11.2) / z, std::exp(9.3 - 11.2) / z};
    for (int k = 0; k < 4; ++k) {
        check(std::abs((double) got_p[k] - exp_p[k]) < 1e-4, "mtp_top4_prob exact softmax probability");
    }

    // Also verify fused top-4 inside mtp_greedy_select_prob_cond and mtp_greedy_select_prob (with & without dvocab)
    void* d_arg_scr = nullptr;
    int32_t* d_out_id = nullptr;
    float* d_out_pr = nullptr;
    int32_t* d_m_out = nullptr;
    float* d_m_pr = nullptr;
    int32_t* d_dvocab = nullptr;
    ck(cudaMalloc(&d_arg_scr, argmax_rows_scratch_bytes(1)), "arg_scr");
    ck(cudaMemset(d_arg_scr, 0, argmax_rows_scratch_bytes(1)), "zero arg_scr");
    ck(cudaMalloc(&d_out_id, 4 * sizeof(int32_t)), "out_id");
    ck(cudaMalloc(&d_out_pr, 4 * sizeof(float)), "out_pr");
    ck(cudaMalloc(&d_m_out, 4 * sizeof(int32_t)), "m_out");
    ck(cudaMalloc(&d_m_pr, 4 * sizeof(float)), "m_pr");
    std::vector<int32_t> h_dv(V);
    for (int i = 0; i < V; ++i) h_dv[i] = i + 100000;
    ck(cudaMalloc(&d_dvocab, V * sizeof(int32_t)), "dvocab");
    ck(cudaMemcpy(d_dvocab, h_dv.data(), V * sizeof(int32_t), cudaMemcpyHostToDevice), "cp dv");

    // 1) mtp_greedy_select_prob_cond fused top-4 (no dvocab)
    ck(cudaMemset(d_t4, 0, 4 * sizeof(int32_t)), "z t4");
    ck(cudaMemset(d_p4, 0, 4 * sizeof(float)), "z p4");
    const bool cond_ok = mtp_greedy_select_prob_cond(
        d_lg, V, nullptr, nullptr, 0, nullptr, nullptr, d_out_id, d_out_pr, nullptr,
        d_m_out, 0, d_m_pr, d_arg_scr, nullptr, nullptr, d_t4, d_p4, d_scr);
    check(cond_ok, "mtp_greedy_select_prob_cond fused top4 supported");
    ck(cudaDeviceSynchronize(), "sync fused cond");
    int32_t f_t[4] = {};
    float f_p[4] = {};
    int32_t f_m0 = -1;
    float f_mp0 = 0.0f;
    ck(cudaMemcpy(f_t, d_t4, sizeof f_t, cudaMemcpyDeviceToHost), "d2h ft");
    ck(cudaMemcpy(f_p, d_p4, sizeof f_p, cudaMemcpyDeviceToHost), "d2h fp");
    ck(cudaMemcpy(&f_m0, d_m_out, sizeof f_m0, cudaMemcpyDeviceToHost), "d2h fm0");
    ck(cudaMemcpy(&f_mp0, d_m_pr, sizeof f_mp0, cudaMemcpyDeviceToHost), "d2h fmp0");
    check(f_m0 == 1234 && f_t[0] == 1234 && f_t[1] == 9876 && f_t[2] == 22222 && f_t[3] == 42,
          "fused cond top-4 exact ids");
    for (int k = 0; k < 4; ++k) {
        check(std::abs((double) f_p[k] - exp_p[k]) < 1e-4, "fused cond top-4 exact prob");
    }
    check(std::abs(f_p[0] - f_mp0) < 1e-6f, "fused cond top-1 matches m_prob");

    // 2) mtp_greedy_select_prob_cond fused top-4 (with dvocab remap, all geometries)
    ck(cudaMemset(d_t4, 0, 4 * sizeof(int32_t)), "z t4 dv");
    ck(cudaMemset(d_p4, 0, 4 * sizeof(float)), "z p4 dv");
    const bool cond_dv_ok = mtp_greedy_select_prob_cond(
        d_lg, V, d_dvocab, nullptr, 0, nullptr, nullptr, d_out_id, d_out_pr, nullptr,
        d_m_out, 0, d_m_pr, d_arg_scr, nullptr, nullptr, d_t4, d_p4, d_scr);
    check(cond_dv_ok, "mtp_greedy_select_prob_cond dvocab fused top4 supported");
    ck(cudaDeviceSynchronize(), "sync fused cond dv");
    ck(cudaMemcpy(f_t, d_t4, sizeof f_t, cudaMemcpyDeviceToHost), "d2h ft dv");
    ck(cudaMemcpy(f_p, d_p4, sizeof f_p, cudaMemcpyDeviceToHost), "d2h fp dv");
    check(f_t[0] == 101234 && f_t[1] == 109876 && f_t[2] == 122222 && f_t[3] == 100042,
          "fused cond top-4 exact dvocab-remapped ids");
    for (int k = 0; k < 4; ++k) {
        check(std::abs((double) f_p[k] - exp_p[k]) < 1e-4, "fused cond dvocab top-4 exact prob");
    }

#if defined(STRATA_Q4_OPT)
    // 3) mtp_greedy_select_prob fused top-4 (with dvocab remap; q4_lite / STRATA_Q4_OPT builds)
    ck(cudaMemset(d_t4, 0, 4 * sizeof(int32_t)), "z t4 2");
    ck(cudaMemset(d_p4, 0, 4 * sizeof(float)), "z p4 2");
    mtp_greedy_select_prob(
        d_lg, V, d_dvocab, nullptr, 0, nullptr, nullptr, d_out_id, d_out_pr, nullptr,
        d_m_out, 0, d_m_pr, d_arg_scr, nullptr, d_t4, d_p4, d_scr);
    ck(cudaDeviceSynchronize(), "sync fused pick");
    ck(cudaMemcpy(f_t, d_t4, sizeof f_t, cudaMemcpyDeviceToHost), "d2h ft2");
    ck(cudaMemcpy(f_p, d_p4, sizeof f_p, cudaMemcpyDeviceToHost), "d2h fp2");
    check(f_t[0] == 101234 && f_t[1] == 109876 && f_t[2] == 122222 && f_t[3] == 100042,
          "fused pick top-4 exact dvocab-remapped ids");
    for (int k = 0; k < 4; ++k) {
        check(std::abs((double) f_p[k] - exp_p[k]) < 1e-4, "fused pick top-4 exact prob");
    }
#endif

    cudaFree(d_arg_scr); cudaFree(d_out_id); cudaFree(d_out_pr);
    cudaFree(d_m_out); cudaFree(d_m_pr); cudaFree(d_dvocab);
    cudaFree(d_lg); cudaFree(d_t4); cudaFree(d_p4); cudaFree(d_scr);
    std::printf("PASS test_mtp_top4_prob_64cta\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("Running core_spec_tree_cuda_test on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_sample_tokens_tree_exact_and_leviathan();
    test_gdn_tree16_and_commit();
    test_qsa_kv_int8_fp16_and_tap_compact();
    test_mtp_top4_prob_64cta();

    if (g_fail != 0) {
        std::fprintf(stderr, "core_spec_tree_cuda_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL core_spec_tree_cuda_test PASSED\n");
    return 0;
}
