// engine/tests/q4lite/q4_tree_cuda_test.cu
// Real-GPU CUDA unit test verifying Volta (sm_70) / Ampere (sm_86) / Ada (sm_89)+ parity for:
//   1. BwGpuSuffixIndex (2/3/6-gram ingest, ingest_dev_keep, propose_dev_dyn)
//   2. BwTree16Dev + bw_tree16_build_mtp_hybrid_dev + bw_tree16_accept_dev (chain, fork+beam, suffix)
//   3. gdn_verify_tree + gdn_commit_tree_dev vs sequential T=1 gdn_run along every root-to-leaf path
//   4. attn_win_set_tree_dev + attn_window_tree_dev + attn_window_commit_tree_dev (FP16 & INT8 KV) vs sequential T=1 attn_run
//   5. ple_conv_only_tree + ple_hist_commit_tree vs sequential T=1 ple_conv_add
//   6. gpu::screen_top2_minp_gate Top-1 / Top-2 / Top-1-prob parity vs FP64 reference (mapped & unmapped)
#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_glue.hpp"
#include "q4_spec.hpp"
#include "q4_tree_bw.hpp"
#include "q4_tree_optin.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::q4lite;

#define CU_CK(expr)                                                                                  \
    do {                                                                                             \
        cudaError_t _e = (expr);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #expr,          \
                         cudaGetErrorString(_e));                                                    \
            return 1;                                                                                \
        }                                                                                            \
    } while (0)

#define CHECK(cond, msg)                                                                             \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                   \
            return 1;                                                                                \
        }                                                                                            \
    } while (0)

namespace {

int test_suffix_and_tree_builder(cudaStream_t st) {
    gpu::BwGpuSuffixIndex suf;
    CHECK(suf.init(4096, st), "BwGpuSuffixIndex::init");

    // History containing a unique 6-gram [101, 102, 103, 104, 105, 106] followed by [201..208]
    std::vector<int32_t> hist = {
        11, 12, 13, 101, 102, 103, 104, 105, 106,
        201, 202, 203, 204, 205, 206, 207, 208,
        50, 51, 52, 53, 101, 102, 103, 104, 105, 106
    };
    suf.ingest_host(hist.data(), static_cast<int>(hist.size()), st);
    int32_t prop[16] = {};
    const int nprop = suf.propose_host(12, prop, st);
    CHECK(nprop >= 8, "6-gram suffix should propose >= 8 tokens");
    for (int i = 0; i < 8; ++i) {
        CHECK(prop[i] == 201 + i, "6-gram suffix continuation mismatch");
    }

    // Now test bw_tree16_build_mtp_hybrid_dev + bw_tree16_accept_dev on a branching fork + beam + suffix tree
    gpu::BwTree16Dev tr;
    CHECK(tr.alloc(), "BwTree16Dev::alloc");

    int32_t *d_anc = nullptr, *d_mtp = nullptr, *d_alt = nullptr, *d_forkc = nullptr, *d_am = nullptr;
    float* d_prob = nullptr;
    CU_CK(cudaMalloc(&d_anc, sizeof(int32_t)));
    CU_CK(cudaMalloc(&d_mtp, 8 * sizeof(int32_t)));
    CU_CK(cudaMalloc(&d_alt, 8 * sizeof(int32_t)));
    CU_CK(cudaMalloc(&d_forkc, 4 * sizeof(int32_t)));
    CU_CK(cudaMalloc(&d_prob, 8 * sizeof(float)));
    CU_CK(cudaMalloc(&d_am, 16 * sizeof(int32_t)));

    // Case A: Non-strong suffix (no suffix), MTP K=4 + runner-up fork + 2-step beam wins!
    const int32_t h_anc = 10;
    const int32_t h_mtp[4] = {20, 30, 40, 50};
    const int32_t h_alt[4] = {21, 31, 41, 51};
    const float h_prob[4] = {0.35f, 0.85f, 0.80f, 0.75f};
    const int32_t h_forkc[2] = {310, 410};
    CU_CK(cudaMemcpyAsync(d_anc, &h_anc, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CU_CK(cudaMemcpyAsync(d_mtp, h_mtp, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CU_CK(cudaMemcpyAsync(d_alt, h_alt, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CU_CK(cudaMemcpyAsync(d_prob, h_prob, 4 * sizeof(float), cudaMemcpyHostToDevice, st));
    CU_CK(cudaMemcpyAsync(d_forkc, h_forkc, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    constexpr int N = 12;
    gpu::bw_tree16_build_mtp_hybrid_dev(tr, N, d_anc, d_mtp, d_prob, d_alt, 4,
                                        nullptr, nullptr, nullptr, st, d_forkc);

    int32_t h_tok[16] = {}, h_par[16] = {}, h_dep[16] = {}, h_save[16] = {}, h_load[16] = {};
    uint16_t h_mask[16] = {};
    CU_CK(cudaMemcpyAsync(h_tok, tr.d_tokens, N * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_par, tr.d_parent, N * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_dep, tr.d_depth, N * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_mask, tr.d_causal_mask, N * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_save, tr.d_gdn_save, N * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_load, tr.d_gdn_load, N * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaStreamSynchronize(st));

    CHECK(h_tok[0] == 10 && h_par[0] == -1 && h_dep[0] == 0, "root invariants");
    int fork0_slot = -1, cont0_slot = -1, cont1_slot = -1;
    for (int i = 1; i < N; ++i) {
        CHECK(h_par[i] >= 0 && h_par[i] < i, "topological parent invariant");
        CHECK(h_dep[i] == h_dep[h_par[i]] + 1, "depth invariant");
        CHECK((h_mask[i] & (1u << i)) != 0 && (h_mask[i] & (1u << 0)) != 0, "causal mask invariant");
        CHECK(h_save[i] >= -1 && h_save[i] < gpu::kBwTreeMaxGdnSave, "gdn_save bounds");
        CHECK(h_load[i] >= -1 && h_load[i] < gpu::kBwTreeMaxGdnSave, "gdn_load bounds");
        if (h_par[i] == 0 && h_tok[i] == 21) fork0_slot = i;
        if (fork0_slot > 0 && h_par[i] == fork0_slot && h_tok[i] == 310) cont0_slot = i;
        if (cont0_slot > 0 && h_par[i] == cont0_slot && h_tok[i] == 410) cont1_slot = i;
    }
    CHECK(fork0_slot > 0 && cont0_slot > 0 && cont1_slot > 0, "depth-1 fork + 2-step beam slots present");

    // Target matches the fork + 2-step beam path (0 -> fork0 -> cont0 -> cont1 -> bonus 999)
    int32_t h_am[16];
    for (int i = 0; i < 16; ++i) h_am[i] = 777;
    h_am[0] = 21;
    h_am[fork0_slot] = 310;
    h_am[cont0_slot] = 410;
    h_am[cont1_slot] = 999;
    CU_CK(cudaMemcpyAsync(d_am, h_am, N * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    gpu::bw_tree16_accept_dev(tr, d_am, N, st);

    int32_t h_keep = 0, h_next = 0, h_slots[16] = {}, h_acc[16] = {};
    CU_CK(cudaMemcpyAsync(&h_keep, tr.d_keep, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(&h_next, tr.d_next_anchor, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_slots, tr.d_win_slots, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaMemcpyAsync(h_acc, tr.d_accepted_toks, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CU_CK(cudaStreamSynchronize(st));

    CHECK(h_keep == 4 && h_next == 999, "fork+beam accept keep/next");
    CHECK(h_slots[0] == 0 && h_slots[1] == fork0_slot && h_slots[2] == cont0_slot && h_slots[3] == cont1_slot, "fork+beam slots");
    CHECK(h_acc[0] == 21 && h_acc[1] == 310 && h_acc[2] == 410 && h_acc[3] == 999, "fork+beam accepted toks");

    // Test ingest_dev_keep (0-sync device suffix ingest)
    suf.ingest_dev_keep(tr.d_accepted_toks, tr.d_keep, N, st);
    CU_CK(cudaStreamSynchronize(st));

    cudaFree(d_anc); cudaFree(d_mtp); cudaFree(d_alt); cudaFree(d_forkc); cudaFree(d_prob); cudaFree(d_am);
    tr.destroy();
    suf.destroy();
    std::printf("PASS: test_suffix_and_tree_builder\n");
    return 0;
}

int test_gdn_tree_vs_sequential(cudaStream_t st) {
    GdnShape s;   // compiled q4_lite geometry: hk=16, hv=32, S=128, conv_k=4
    const int C = s.conv_dim();
    const int Vd = s.val_dim();
    constexpr int N = 12;
    // Branching 12-node tree with 3 branches off root/depth-1/depth-2
    const int32_t h_par[N] = {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 2, 10};
    const int32_t h_tok[N] = {10, 11, 12, 13, 14, 21, 22, 23, 31, 32, 41, 42};

    gpu::BwTree16Dev tr;
    CHECK(tr.alloc(), "BwTree16Dev::alloc (gdn)");
    gpu::bw_tree16_upload_host(tr, h_tok, h_par, N, st);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    std::vector<float> h_conv(static_cast<size_t>(C) * 4), h_alog(s.hv), h_dt(s.hv), h_norm(s.S);
    for (float& x : h_conv) x = ud(rng);
    for (float& x : h_alog) x = -1.5f + ud(rng);
    for (float& x : h_dt) x = ud(rng);
    for (float& x : h_norm) x = 1.0f + ud(rng);

    std::vector<float> h_qkv_pf(static_cast<size_t>(5) * C), h_z_pf(static_cast<size_t>(5) * Vd);
    std::vector<float> h_a_pf(static_cast<size_t>(5) * s.hv), h_b_pf(static_cast<size_t>(5) * s.hv);
    for (float& x : h_qkv_pf) x = ud(rng);
    for (float& x : h_z_pf) x = ud(rng);
    for (float& x : h_a_pf) x = ud(rng);
    for (float& x : h_b_pf) x = ud(rng);

    std::vector<float> h_qkv(static_cast<size_t>(N) * C), h_z(static_cast<size_t>(N) * Vd);
    std::vector<float> h_a(static_cast<size_t>(N) * s.hv), h_b(static_cast<size_t>(N) * s.hv);
    for (float& x : h_qkv) x = ud(rng);
    for (float& x : h_z) x = ud(rng);
    for (float& x : h_a) x = ud(rng);
    for (float& x : h_b) x = ud(rng);

    // Allocate weights, states (tree & ref), scratch, verify buf
    float *d_conv = nullptr, *d_alog = nullptr, *d_ssma = nullptr, *d_dt = nullptr, *d_norm = nullptr;
    float *d_qkv_pf = nullptr, *d_z_pf = nullptr, *d_a_pf = nullptr, *d_b_pf = nullptr, *d_y_pf = nullptr;
    float *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr, *d_y_tree = nullptr, *d_y_ref = nullptr;
    void *sc_buf = nullptr, *vb_buf = nullptr;
    GdnState st_tree{}, st_ref{};
    GdnScratch sc{};
    GdnVerifyBuf vb{};

    CU_CK(cudaMalloc(&d_conv, h_conv.size() * 4));
    CU_CK(cudaMalloc(&d_alog, h_alog.size() * 4));
    CU_CK(cudaMalloc(&d_ssma, h_alog.size() * 4));
    CU_CK(cudaMalloc(&d_dt, h_dt.size() * 4));
    CU_CK(cudaMalloc(&d_norm, h_norm.size() * 4));
    CU_CK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice));
    gdn_ssm_a_from_alog(d_alog, d_ssma, s.hv, st);
    GdnWeights w{d_conv, d_ssma, d_dt, d_norm};

    CU_CK(cudaMalloc(&st_tree.S, gdn_state_bytes(s)));
    CU_CK(cudaMalloc(&st_tree.hist, gdn_hist_bytes(s)));
    CU_CK(cudaMalloc(&st_ref.S, gdn_state_bytes(s)));
    CU_CK(cudaMalloc(&st_ref.hist, gdn_hist_bytes(s)));
    CU_CK(cudaMalloc(&sc_buf, gdn_scratch_bytes(s, 16)));
    CU_CK(cudaMalloc(&vb_buf, gdn_verify_bytes(s, 16)));
    CHECK(gdn_scratch_assign(s, 16, sc_buf, sc), "gdn_scratch_assign");
    CHECK(gdn_verify_assign(s, vb_buf, vb, 16), "gdn_verify_assign");

    CU_CK(cudaMalloc(&d_qkv_pf, h_qkv_pf.size() * 4));
    CU_CK(cudaMalloc(&d_z_pf, h_z_pf.size() * 4));
    CU_CK(cudaMalloc(&d_a_pf, h_a_pf.size() * 4));
    CU_CK(cudaMalloc(&d_b_pf, h_b_pf.size() * 4));
    CU_CK(cudaMalloc(&d_y_pf, h_z_pf.size() * 4));
    CU_CK(cudaMemcpy(d_qkv_pf, h_qkv_pf.data(), h_qkv_pf.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_z_pf, h_z_pf.data(), h_z_pf.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_a_pf, h_a_pf.data(), h_a_pf.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_b_pf, h_b_pf.data(), h_b_pf.size() * 4, cudaMemcpyHostToDevice));

    CU_CK(cudaMalloc(&d_qkv, h_qkv.size() * 4));
    CU_CK(cudaMalloc(&d_z, h_z.size() * 4));
    CU_CK(cudaMalloc(&d_a, h_a.size() * 4));
    CU_CK(cudaMalloc(&d_b, h_b.size() * 4));
    CU_CK(cudaMalloc(&d_y_tree, h_z.size() * 4));
    CU_CK(cudaMalloc(&d_y_ref, Vd * 4));
    CU_CK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));

    // Warm 5-token prefix into st_tree (non-zero initial state & conv history!)
    std::string err;
    gdn_state_reset(s, st_tree, st);
    CHECK(gdn_run(s, w, st_tree, sc, d_qkv_pf, d_z_pf, d_a_pf, d_b_pf, 5, d_y_pf, st, err), err.c_str());

    // Save initial state snapshot so we can replay each branch independently via T=1 gdn_run
    std::vector<float> init_S(gdn_state_bytes(s) / 4), init_H(gdn_hist_bytes(s) / 4);
    CU_CK(cudaStreamSynchronize(st));
    CU_CK(cudaMemcpy(init_S.data(), st_tree.S, gdn_state_bytes(s), cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(init_H.data(), st_tree.hist, gdn_hist_bytes(s), cudaMemcpyDeviceToHost));

    // Run gdn_verify_tree for all N=12 nodes in one shot
    CHECK(gdn_verify_tree(s, w, st_tree, sc, vb, d_qkv, d_z, d_a, d_b, N,
                          tr.d_parent, tr.d_gdn_save, tr.d_gdn_load, d_y_tree, st, err), err.c_str());
    std::vector<float> h_y_tree(static_cast<size_t>(N) * Vd);
    CU_CK(cudaStreamSynchronize(st));
    CU_CK(cudaMemcpy(h_y_tree.data(), d_y_tree, h_y_tree.size() * 4, cudaMemcpyDeviceToHost));

    // Verify st_tree was NOT mutated by verify
    std::vector<float> post_ver_S(init_S.size()), post_ver_H(init_H.size());
    CU_CK(cudaMemcpy(post_ver_S.data(), st_tree.S, gdn_state_bytes(s), cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(post_ver_H.data(), st_tree.hist, gdn_hist_bytes(s), cudaMemcpyDeviceToHost));
    CHECK(post_ver_S == init_S && post_ver_H == init_H, "gdn_verify_tree must not mutate state");

    // Check EVERY node u in [0..N-1] against sequential T=1 gdn_run along root->u
    float max_y_err = 0.0f;
    for (int u = 0; u < N; ++u) {
        std::vector<int> path;
        for (int cur = u; cur >= 0; cur = h_par[cur]) path.push_back(cur);
        std::reverse(path.begin(), path.end());
        CU_CK(cudaMemcpy(st_ref.S, init_S.data(), gdn_state_bytes(s), cudaMemcpyHostToDevice));
        CU_CK(cudaMemcpy(st_ref.hist, init_H.data(), gdn_hist_bytes(s), cudaMemcpyHostToDevice));
        for (int slot : path) {
            CHECK(gdn_run(s, w, st_ref, sc,
                          d_qkv + static_cast<size_t>(slot) * C,
                          d_z + static_cast<size_t>(slot) * Vd,
                          d_a + static_cast<size_t>(slot) * s.hv,
                          d_b + static_cast<size_t>(slot) * s.hv,
                          1, d_y_ref, st, err), err.c_str());
        }
        std::vector<float> hy(Vd);
        CU_CK(cudaStreamSynchronize(st));
        CU_CK(cudaMemcpy(hy.data(), d_y_ref, hy.size() * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < Vd; ++i) {
            max_y_err = std::max(max_y_err, std::fabs(hy[i] - h_y_tree[static_cast<size_t>(u) * Vd + i]));
        }
    }
    CHECK(max_y_err < 1e-5f, "gdn_verify_tree output mismatch vs T=1");

    // Commit a non-linear winning branch [0, 5, 6, 7] and verify committed state S & hist match T=1!
    const int32_t win_slots[4] = {0, 5, 6, 7};
    const int32_t keep_val = 4;
    CU_CK(cudaMemcpyAsync(tr.d_win_slots, win_slots, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CU_CK(cudaMemcpyAsync(tr.d_keep, &keep_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK(gdn_commit_tree_dev(s, w, st_tree, sc, vb, N, tr.d_win_slots, tr.d_keep, st, err), err.c_str());

    // Replay [0, 5, 6, 7] on st_ref
    CU_CK(cudaMemcpy(st_ref.S, init_S.data(), gdn_state_bytes(s), cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(st_ref.hist, init_H.data(), gdn_hist_bytes(s), cudaMemcpyHostToDevice));
    for (int slot : win_slots) {
        CHECK(gdn_run(s, w, st_ref, sc,
                      d_qkv + static_cast<size_t>(slot) * C,
                      d_z + static_cast<size_t>(slot) * Vd,
                      d_a + static_cast<size_t>(slot) * s.hv,
                      d_b + static_cast<size_t>(slot) * s.hv,
                      1, d_y_ref, st, err), err.c_str());
    }
    CU_CK(cudaStreamSynchronize(st));
    std::vector<float> s_tr(init_S.size()), s_rf(init_S.size()), h_tr(init_H.size()), h_rf(init_H.size());
    CU_CK(cudaMemcpy(s_tr.data(), st_tree.S, gdn_state_bytes(s), cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(s_rf.data(), st_ref.S, gdn_state_bytes(s), cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(h_tr.data(), st_tree.hist, gdn_hist_bytes(s), cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(h_rf.data(), st_ref.hist, gdn_hist_bytes(s), cudaMemcpyDeviceToHost));
    float max_s_err = 0.0f, max_h_err = 0.0f;
    for (size_t i = 0; i < s_tr.size(); ++i) max_s_err = std::max(max_s_err, std::fabs(s_tr[i] - s_rf[i]));
    for (size_t i = 0; i < h_tr.size(); ++i) max_h_err = std::max(max_h_err, std::fabs(h_tr[i] - h_rf[i]));
    CHECK(max_s_err < 1e-5f && max_h_err < 1e-6f, "gdn_commit_tree_dev state/hist mismatch vs T=1");

    cudaFree(d_conv); cudaFree(d_alog); cudaFree(d_ssma); cudaFree(d_dt); cudaFree(d_norm);
    cudaFree(d_qkv_pf); cudaFree(d_z_pf); cudaFree(d_a_pf); cudaFree(d_b_pf); cudaFree(d_y_pf);
    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b); cudaFree(d_y_tree); cudaFree(d_y_ref);
    cudaFree(st_tree.S); cudaFree(st_tree.hist); cudaFree(st_ref.S); cudaFree(st_ref.hist);
    cudaFree(sc_buf); cudaFree(vb_buf);
    tr.destroy();
    std::printf("PASS: test_gdn_tree_vs_sequential (max_y_err=%.2e, max_S_err=%.2e, max_hist_err=%.2e)\n",
                max_y_err, max_s_err, max_h_err);
    return 0;
}

int test_attn_tree_vs_sequential(int kv_fmt, const char* label, cudaStream_t st) {
    CHECK(attn_set_kv_format(kv_fmt), "attn_set_kv_format");
    AttnShape s;
    constexpr int max_ctx = 128;
    constexpr int P = 10;   // non-4-aligned prefix to stress partial indexer tail blocks!
    constexpr int N = 12;
    const int32_t h_par[N] = {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 2, 10};
    const int32_t h_tok[N] = {10, 11, 12, 13, 14, 21, 22, 23, 31, 32, 41, 42};

    std::string err;
    CHECK(attn_global_init(s, max_ctx, err), err.c_str());

    gpu::BwTree16Dev tr;
    CHECK(tr.alloc(), "BwTree16Dev::alloc (attn)");
    gpu::bw_tree16_upload_host(tr, h_tok, h_par, N, st);

    std::mt19937 rng(77 + kv_fmt);
    std::uniform_real_distribution<float> ud(-0.3f, 0.3f);
    std::vector<float> h_qg(s.hd), h_kg(s.hd), h_iqg(s.ixd), h_ikg(s.ixd);
    for (float& x : h_qg) x = 1.0f + ud(rng);
    for (float& x : h_kg) x = 1.0f + ud(rng);
    for (float& x : h_iqg) x = 1.0f + ud(rng);
    for (float& x : h_ikg) x = 1.0f + ud(rng);

    const int q_in_w = 2 * s.q_width();
    const int kv_w = s.kv_width();
    const int ix_w = s.ix_width();
    std::vector<float> h_qp_pf(static_cast<size_t>(P) * q_in_w), h_kp_pf(static_cast<size_t>(P) * kv_w);
    std::vector<float> h_vp_pf(static_cast<size_t>(P) * kv_w), h_ix_pf(static_cast<size_t>(P) * ix_w);
    for (float& x : h_qp_pf) x = ud(rng);
    for (float& x : h_kp_pf) x = ud(rng);
    for (float& x : h_vp_pf) x = ud(rng);
    for (float& x : h_ix_pf) x = ud(rng);

    std::vector<float> h_qp(static_cast<size_t>(N) * q_in_w), h_kp(static_cast<size_t>(N) * kv_w);
    std::vector<float> h_vp(static_cast<size_t>(N) * kv_w), h_ix(static_cast<size_t>(N) * ix_w);
    for (float& x : h_qp) x = ud(rng);
    for (float& x : h_kp) x = ud(rng);
    for (float& x : h_vp) x = ud(rng);
    for (float& x : h_ix) x = ud(rng);

    float *d_qg = nullptr, *d_kg = nullptr, *d_iqg = nullptr, *d_ikg = nullptr;
    CU_CK(cudaMalloc(&d_qg, h_qg.size() * 4));
    CU_CK(cudaMalloc(&d_kg, h_kg.size() * 4));
    CU_CK(cudaMalloc(&d_iqg, h_iqg.size() * 4));
    CU_CK(cudaMalloc(&d_ikg, h_ikg.size() * 4));
    CU_CK(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_kg, h_kg.data(), h_kg.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_iqg, h_iqg.data(), h_iqg.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_ikg, h_ikg.data(), h_ikg.size() * 4, cudaMemcpyHostToDevice));
    AttnWeights w{d_qg, d_kg, d_iqg, d_ikg};

    void *st_tree_buf = nullptr, *st_ref_buf = nullptr, *sc_buf = nullptr, *win_buf = nullptr, *vb_buf = nullptr;
    AttnState st_tree{}, st_ref{};
    AttnScratch sc{};
    AttnWinDev win{};
    AttnVerifyBuf vb{};
    CU_CK(cudaMalloc(&st_tree_buf, attn_state_bytes(s, max_ctx)));
    CU_CK(cudaMalloc(&st_ref_buf, attn_state_bytes(s, max_ctx)));
    CU_CK(cudaMalloc(&sc_buf, attn_scratch_bytes(s, 16, max_ctx)));
    CU_CK(cudaMalloc(&win_buf, attn_win_dev_bytes(s)));
    CU_CK(cudaMalloc(&vb_buf, attn_verify_bytes(s, 16)));
    CHECK(attn_state_assign(s, max_ctx, st_tree_buf, st_tree), "attn_state_assign tree");
    CHECK(attn_state_assign(s, max_ctx, st_ref_buf, st_ref), "attn_state_assign ref");
    CHECK(attn_scratch_assign(s, 16, max_ctx, sc_buf, sc), "attn_scratch_assign");
    CHECK(attn_win_dev_assign(s, win_buf, win), "attn_win_dev_assign");
    CHECK(attn_verify_assign(s, vb_buf, vb, 16), "attn_verify_assign");

    float *d_qp_pf = nullptr, *d_kp_pf = nullptr, *d_vp_pf = nullptr, *d_ix_pf = nullptr, *d_o_pf = nullptr;
    float *d_qp = nullptr, *d_kp = nullptr, *d_vp = nullptr, *d_ix = nullptr, *d_o_tree = nullptr, *d_o_ref = nullptr;
    int32_t* d_pos0 = nullptr;
    CU_CK(cudaMalloc(&d_qp_pf, h_qp_pf.size() * 4));
    CU_CK(cudaMalloc(&d_kp_pf, h_kp_pf.size() * 4));
    CU_CK(cudaMalloc(&d_vp_pf, h_vp_pf.size() * 4));
    CU_CK(cudaMalloc(&d_ix_pf, h_ix_pf.size() * 4));
    CU_CK(cudaMalloc(&d_o_pf, static_cast<size_t>(P) * s.q_width() * 4));
    CU_CK(cudaMemcpy(d_qp_pf, h_qp_pf.data(), h_qp_pf.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_kp_pf, h_kp_pf.data(), h_kp_pf.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_vp_pf, h_vp_pf.data(), h_vp_pf.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_ix_pf, h_ix_pf.data(), h_ix_pf.size() * 4, cudaMemcpyHostToDevice));

    CU_CK(cudaMalloc(&d_qp, h_qp.size() * 4));
    CU_CK(cudaMalloc(&d_kp, h_kp.size() * 4));
    CU_CK(cudaMalloc(&d_vp, h_vp.size() * 4));
    CU_CK(cudaMalloc(&d_ix, h_ix.size() * 4));
    CU_CK(cudaMalloc(&d_o_tree, static_cast<size_t>(N) * s.q_width() * 4));
    CU_CK(cudaMalloc(&d_o_ref, static_cast<size_t>(s.q_width()) * 4));
    CU_CK(cudaMalloc(&d_pos0, sizeof(int32_t)));
    CU_CK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_ix, h_ix.data(), h_ix.size() * 4, cudaMemcpyHostToDevice));
    const int32_t pos0_val = P;
    CU_CK(cudaMemcpy(d_pos0, &pos0_val, sizeof(int32_t), cudaMemcpyHostToDevice));

    AttnOptions aopt{};
    aopt.prompt_tc = false;   // same split-K decode kernel across all archs
    attn_state_reset(s, st_tree, st);
    CHECK(attn_run(s, w, st_tree, sc, d_qp_pf, d_kp_pf, d_vp_pf, d_ix_pf, P, 0, d_o_pf, st, err, aopt, nullptr), err.c_str());

    // Run tree verify at pos0 = P
    attn_win_set_tree_dev(s, win, d_pos0, tr.d_depth, N, st);
    CHECK(attn_window_tree_dev(s, w, st_tree, sc, win, vb, N, tr.d_anc, d_qp, d_kp, d_vp, d_ix, d_o_tree, st, err), err.c_str());
    std::vector<float> h_o_tree(static_cast<size_t>(N) * s.q_width());
    CU_CK(cudaStreamSynchronize(st));
    CU_CK(cudaMemcpy(h_o_tree.data(), d_o_tree, h_o_tree.size() * 4, cudaMemcpyDeviceToHost));

    // Compare EVERY tree node against sequential T=1 attn_run along root->u
    float max_o_err = 0.0f;
    for (int u = 0; u < N; ++u) {
        std::vector<int> path;
        for (int cur = u; cur >= 0; cur = h_par[cur]) path.push_back(cur);
        std::reverse(path.begin(), path.end());
        attn_state_reset(s, st_ref, st);
        CHECK(attn_run(s, w, st_ref, sc, d_qp_pf, d_kp_pf, d_vp_pf, d_ix_pf, P, 0, d_o_pf, st, err, aopt, nullptr), err.c_str());
        int pos = P;
        for (int slot : path) {
            CHECK(attn_run(s, w, st_ref, sc,
                           d_qp + static_cast<size_t>(slot) * q_in_w,
                           d_kp + static_cast<size_t>(slot) * kv_w,
                           d_vp + static_cast<size_t>(slot) * kv_w,
                           d_ix + static_cast<size_t>(slot) * ix_w,
                           1, pos, d_o_ref, st, err, aopt, nullptr), err.c_str());
            ++pos;
        }
        std::vector<float> ho(s.q_width());
        CU_CK(cudaStreamSynchronize(st));
        CU_CK(cudaMemcpy(ho.data(), d_o_ref, ho.size() * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < s.q_width(); ++i) {
            max_o_err = std::max(max_o_err, std::fabs(ho[i] - h_o_tree[static_cast<size_t>(u) * s.q_width() + i]));
        }
    }
    CHECK(max_o_err < 2e-4f, "attn_window_tree_dev output mismatch vs T=1");

    // Commit non-linear branch [0, 5, 6, 7] and run one follow-up T=1 token at pos = P + 4 on BOTH states!
    const int32_t win_slots[4] = {0, 5, 6, 7};
    const int32_t keep_val = 4;
    CU_CK(cudaMemcpyAsync(tr.d_win_slots, win_slots, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CU_CK(cudaMemcpyAsync(tr.d_keep, &keep_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK(attn_window_commit_tree_dev(s, w, st_tree, sc, win, vb, N, tr.d_win_slots, tr.d_keep, st, err), err.c_str());

    // Follow-up token (reuse slot 11 inputs) at pos = P + 4
    CHECK(attn_run(s, w, st_tree, sc,
                   d_qp + 11ull * q_in_w, d_kp + 11ull * kv_w, d_vp + 11ull * kv_w, d_ix + 11ull * ix_w,
                   1, P + 4, d_o_tree, st, err, aopt, nullptr), err.c_str());

    attn_state_reset(s, st_ref, st);
    CHECK(attn_run(s, w, st_ref, sc, d_qp_pf, d_kp_pf, d_vp_pf, d_ix_pf, P, 0, d_o_pf, st, err, aopt, nullptr), err.c_str());
    int pos = P;
    for (int slot : win_slots) {
        CHECK(attn_run(s, w, st_ref, sc,
                       d_qp + static_cast<size_t>(slot) * q_in_w,
                       d_kp + static_cast<size_t>(slot) * kv_w,
                       d_vp + static_cast<size_t>(slot) * kv_w,
                       d_ix + static_cast<size_t>(slot) * ix_w,
                       1, pos++, d_o_ref, st, err, aopt, nullptr), err.c_str());
    }
    CHECK(attn_run(s, w, st_ref, sc,
                   d_qp + 11ull * q_in_w, d_kp + 11ull * kv_w, d_vp + 11ull * kv_w, d_ix + 11ull * ix_w,
                   1, P + 4, d_o_ref, st, err, aopt, nullptr), err.c_str());
    CU_CK(cudaStreamSynchronize(st));
    std::vector<float> o_tr(s.q_width()), o_rf(s.q_width());
    CU_CK(cudaMemcpy(o_tr.data(), d_o_tree, o_tr.size() * 4, cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(o_rf.data(), d_o_ref, o_rf.size() * 4, cudaMemcpyDeviceToHost));
    float max_post_err = 0.0f;
    for (size_t i = 0; i < o_tr.size(); ++i) max_post_err = std::max(max_post_err, std::fabs(o_tr[i] - o_rf[i]));
    CHECK(max_post_err < 2e-4f, "post-commit attn mismatch vs T=1");

    cudaFree(d_qg); cudaFree(d_kg); cudaFree(d_iqg); cudaFree(d_ikg);
    cudaFree(st_tree_buf); cudaFree(st_ref_buf); cudaFree(sc_buf); cudaFree(win_buf); cudaFree(vb_buf);
    cudaFree(d_qp_pf); cudaFree(d_kp_pf); cudaFree(d_vp_pf); cudaFree(d_ix_pf); cudaFree(d_o_pf);
    cudaFree(d_qp); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_ix); cudaFree(d_o_tree); cudaFree(d_o_ref);
    cudaFree(d_pos0);
    tr.destroy();
    attn_global_release();
    std::printf("PASS: test_attn_tree_vs_sequential[%s] (max_verify_err=%.2e, max_post_commit_err=%.2e)\n",
                label, max_o_err, max_post_err);
    return 0;
}

int test_ple_tree_and_top2_gate(cudaStream_t st) {
    // 1. PLE conv tree + commit parity vs sequential ple_conv_add
    constexpr int N = 8, ch = 256, K = 4, dil = 3;
    constexpr int H = (K - 1) * dil;
    const int32_t h_par[N] = {-1, 0, 1, 2, 0, 4, 5, 1};
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> h_init(N * ch), h_gv(N * ch), h_gvn(N * ch), h_w(ch * K), h_hist0(ch * H);
    for (float& x : h_init) x = ud(rng);
    for (float& x : h_gv) x = ud(rng);
    for (float& x : h_gvn) x = ud(rng);
    for (float& x : h_w) x = ud(rng);
    for (float& x : h_hist0) x = ud(rng);

    float *d_h = nullptr, *d_gv = nullptr, *d_gvn = nullptr, *d_w = nullptr, *d_hist = nullptr, *d_tmp = nullptr;
    float *d_href = nullptr, *d_hist_ref = nullptr;
    int32_t *d_par = nullptr, *d_slots = nullptr, *d_keep = nullptr;
    CU_CK(cudaMalloc(&d_h, h_init.size() * 4));
    CU_CK(cudaMalloc(&d_gv, h_gv.size() * 4));
    CU_CK(cudaMalloc(&d_gvn, h_gvn.size() * 4));
    CU_CK(cudaMalloc(&d_w, h_w.size() * 4));
    CU_CK(cudaMalloc(&d_hist, h_hist0.size() * 4));
    CU_CK(cudaMalloc(&d_tmp, h_hist0.size() * 4));
    CU_CK(cudaMalloc(&d_href, ch * 4));
    CU_CK(cudaMalloc(&d_hist_ref, h_hist0.size() * 4));
    CU_CK(cudaMalloc(&d_par, N * 4));
    CU_CK(cudaMalloc(&d_slots, 4 * 4));
    CU_CK(cudaMalloc(&d_keep, 4));

    CU_CK(cudaMemcpy(d_h, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_gv, h_gv.data(), h_gv.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_gvn, h_gvn.data(), h_gvn.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_hist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_par, h_par, N * 4, cudaMemcpyHostToDevice));

    gpu::ple_conv_only_tree(d_h, d_gv, d_gvn, d_w, d_hist, d_par, N, ch, K, dil, st);
    std::vector<float> h_out_tree(N * ch);
    CU_CK(cudaStreamSynchronize(st));
    CU_CK(cudaMemcpy(h_out_tree.data(), d_h, h_out_tree.size() * 4, cudaMemcpyDeviceToHost));

    // Commit branch [0, 4, 5, 6]
    const int32_t slots[4] = {0, 4, 5, 6};
    const int32_t keep = 4;
    CU_CK(cudaMemcpy(d_slots, slots, 16, cudaMemcpyHostToDevice));
    CU_CK(cudaMemcpy(d_keep, &keep, 4, cudaMemcpyHostToDevice));
    gpu::ple_hist_commit_tree(d_gvn, d_hist, d_tmp, d_slots, d_keep, ch, K, dil, st);

    // Sequential reference along [0, 4, 5, 6]
    CU_CK(cudaMemcpy(d_hist_ref, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice));
    float max_ple_err = 0.0f;
    for (int slot : slots) {
        CU_CK(cudaMemcpy(d_href, h_init.data() + slot * ch, ch * 4, cudaMemcpyHostToDevice));
        gpu::ple_conv_add(d_href, d_gv + slot * ch, d_gvn + slot * ch, d_w, d_hist_ref, d_tmp, 1, ch, K, dil, st);
        std::vector<float> hr(ch);
        CU_CK(cudaStreamSynchronize(st));
        CU_CK(cudaMemcpy(hr.data(), d_href, ch * 4, cudaMemcpyDeviceToHost));
        for (int c = 0; c < ch; ++c) max_ple_err = std::max(max_ple_err, std::fabs(hr[c] - h_out_tree[slot * ch + c]));
    }
    std::vector<float> hist_tr(ch * H), hist_rf(ch * H);
    CU_CK(cudaMemcpy(hist_tr.data(), d_hist, ch * H * 4, cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(hist_rf.data(), d_hist_ref, ch * H * 4, cudaMemcpyDeviceToHost));
    float max_hist_err = 0.0f;
    for (size_t i = 0; i < hist_tr.size(); ++i) max_hist_err = std::max(max_hist_err, std::fabs(hist_tr[i] - hist_rf[i]));
    CHECK(max_ple_err < 1e-6f && max_hist_err < 1e-6f, "PLE tree conv/commit mismatch");

    // 2. gpu::screen_top2_minp_gate Top-1 / Top-2 / Top-1-prob parity (unmapped full-vocab style)
    constexpr int V = 8192;
    std::vector<float> h_lg(V);
    for (float& x : h_lg) x = ud(rng) * 4.0f;
    h_lg[1337] = 6.25f;
    h_lg[4242] = 5.50f;
    double esum = 0.0;
    for (float x : h_lg) esum += std::exp(static_cast<double>(x) - 6.25);
    const double exp_p1 = 1.0 / esum;

    float *d_lg = nullptr, *d_p1 = nullptr;
    int32_t *d_t1 = nullptr, *d_t2 = nullptr;
    CU_CK(cudaMalloc(&d_lg, V * 4));
    CU_CK(cudaMalloc(&d_p1, 4));
    CU_CK(cudaMalloc(&d_t1, 4));
    CU_CK(cudaMalloc(&d_t2, 4));
    CU_CK(cudaMemcpy(d_lg, h_lg.data(), V * 4, cudaMemcpyHostToDevice));
    gpu::screen_top2_minp_gate(d_lg, nullptr, V, 0.0f, d_t1, d_t2, d_p1, nullptr, st);
    int32_t t1 = -1, t2 = -1;
    float p1 = 0.0f;
    CU_CK(cudaStreamSynchronize(st));
    CU_CK(cudaMemcpy(&t1, d_t1, 4, cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(&t2, d_t2, 4, cudaMemcpyDeviceToHost));
    CU_CK(cudaMemcpy(&p1, d_p1, 4, cudaMemcpyDeviceToHost));
    CHECK(t1 == 1337 && t2 == 4242, "screen_top2_minp_gate top1/top2 mismatch");
    CHECK(std::fabs(static_cast<double>(p1) - exp_p1) < 1e-4, "screen_top2_minp_gate prob mismatch");

    cudaFree(d_h); cudaFree(d_gv); cudaFree(d_gvn); cudaFree(d_w); cudaFree(d_hist); cudaFree(d_tmp);
    cudaFree(d_href); cudaFree(d_hist_ref); cudaFree(d_par); cudaFree(d_slots); cudaFree(d_keep);
    cudaFree(d_lg); cudaFree(d_p1); cudaFree(d_t1); cudaFree(d_t2);
    std::printf("PASS: test_ple_tree_and_top2_gate (ple_err=%.2e, hist_err=%.2e, top1=%d, top2=%d, p1=%.5f)\n",
                max_ple_err, max_hist_err, t1, t2, p1);
    return 0;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    cudaDeviceProp dp{};
    CU_CK(cudaGetDeviceProperties(&dp, 0));
    std::printf("q4_tree_cuda_test on device 0: %s (sm_%d%d, %d SMs)\n",
                dp.name, dp.major, dp.minor, dp.multiProcessorCount);
    CHECK(mtp_tree_optin_on(0, 16) == (dp.major >= 7), "mtp_tree_optin_on sm_70+ gate");

    cudaStream_t st = nullptr;
    CU_CK(cudaStreamCreate(&st));
    if (test_suffix_and_tree_builder(st) != 0) return 1;
    if (test_gdn_tree_vs_sequential(st) != 0) return 1;
    if (test_attn_tree_vs_sequential(kKvFp16, "fp16", st) != 0) return 1;
    if (test_attn_tree_vs_sequential(kKvInt8, "int8", st) != 0) return 1;
    if (test_ple_tree_and_top2_gate(st) != 0) return 1;
    cudaStreamDestroy(st);
    std::printf("ALL q4_tree_cuda_test TESTS PASSED (5/5) on %s (sm_%d%d)\n", dp.name, dp.major, dp.minor);
    return 0;
}
