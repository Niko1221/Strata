// tests/cuda/tree_verify_parity.cpp - GPU parity & microbench for Spec S2 UBTree + Bole/TreeWY kernels.
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/spec/ubtree.hpp"

#include <cuda_fp16.h>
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

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32_h(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Standalone FP64 sequential GDN tree reference oracle (ground truth across arbitrary tree topologies).
void gdn_tree_fp64_oracle(const std::vector<float>& state_in, const std::vector<float>& hbuf,
                          const std::vector<float>& gate, const std::vector<float>& beta,
                          const std::vector<float>& z, const std::vector<float>& gamma,
                          float eps, int h_k, int h_v, int T, const int32_t* parent,
                          std::vector<double>& y_out, std::vector<std::vector<double>>& s_nodes_out) {
    constexpr int S = 128;
    const int qk = S * h_k;
    const int C = 2 * qk + S * h_v;
    const int vdim = S * h_v;
    y_out.assign((size_t) T * vdim, 0.0);
    s_nodes_out.assign((size_t) T, std::vector<double>((size_t) S * h_v * S, 0.0));

    for (int head = 0; head < h_v; ++head) {
        const int qh = STRATA_GDN_QH(head, h_k, h_v);
        std::vector<std::vector<double>> S_node((size_t) T, std::vector<double>(S * S, 0.0));
        std::vector<double> S_init(S * S, 0.0);
        for (int r = 0; r < S; ++r)
            for (int c = 0; c < S; ++c)
                S_init[r * S + c] = (double) state_in[((size_t) r * h_v + head) * S + c];

        for (int u = 0; u < T; ++u) {
            const std::vector<double>& Sp = (parent[u] < 0) ? S_init : S_node[(size_t) parent[u]];
            std::vector<double>& Su = S_node[(size_t) u];
            const double g = std::exp((double) gate[(size_t) u * h_v + head]);
            const double b = (double) beta[(size_t) u * h_v + head];
            const float* hu = hbuf.data() + (size_t) u * C;

            double kv[S] = {};
            for (int r = 0; r < S; ++r) {
                const double kr = (double) hu[qk + qh * S + r];
                for (int c = 0; c < S; ++c) kv[c] += Sp[r * S + c] * kr;
            }
            double delta[S];
            for (int c = 0; c < S; ++c) delta[c] = b * ((double) hu[2 * qk + head * S + c] - g * kv[c]);
            for (int r = 0; r < S; ++r) {
                const double kr = (double) hu[qk + qh * S + r];
                for (int c = 0; c < S; ++c) Su[r * S + c] = g * Sp[r * S + c] + kr * delta[c];
            }
            for (int r = 0; r < S; ++r)
                for (int c = 0; c < S; ++c)
                    s_nodes_out[(size_t) u][((size_t) r * h_v + head) * S + c] = Su[r * S + c];

            double o[S] = {};
            double ss = 0.0;
            const double inv_s = 1.0 / std::sqrt((double) S);
            for (int r = 0; r < S; ++r) {
                const double qr = (double) hu[qh * S + r];
                for (int c = 0; c < S; ++c) o[c] += Su[r * S + c] * qr;
            }
            for (int c = 0; c < S; ++c) {
                o[c] *= inv_s;
                ss += o[c] * o[c];
            }
            const double scale = 1.0 / std::sqrt(ss / (double) S + (double) eps);
            for (int c = 0; c < S; ++c) {
                const double zz = (double) z[(size_t) u * vdim + head * S + c];
                const double sig = 1.0 / (1.0 + std::exp(-zz));
                y_out[(size_t) u * vdim + head * S + c] = o[c] * scale * (double) gamma[c] * sig;
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("tree_verify_parity: no CUDA device (SKIP)\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // ------------------------------------------------------------------------
    // Test 1: df2_select_tree (BF16) vs exact host select_ubtree_host
    // ------------------------------------------------------------------------
    {
        constexpr int RANK = 256, ROWS = 7, V = 64;
        std::vector<float> hp(ROWS * RANK), unary(ROWS * 16);
        std::vector<int32_t> cand(ROWS * 16);
        std::vector<uint16_t> pred_cb(V * RANK), succ_cb(V * RANK);
        for (float& x : hp) x = nd(rng);
        for (float& x : unary) x = nd(rng) * 2.0f;
        for (int d = 0; d < ROWS; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d * 7 + j * 3) % V;
        for (uint16_t& x : pred_cb) x = f32_to_bf16(nd(rng) * 0.25f);
        for (uint16_t& x : succ_cb) x = f32_to_bf16(nd(rng) * 0.25f);
        const int32_t anchor = 5;

        const auto ref = strata::spec::select_ubtree_host(ROWS, anchor, cand.data(), [&](int d, int32_t prev, float out[16]) {
            for (int j = 0; j < 16; ++j) {
                const int t = cand[d * 16 + j];
                float acc = 0.0f;
                for (int r = 0; r < RANK; ++r)
                    acc += bf16_to_f32_h(succ_cb[t * RANK + r]) * (bf16_to_f32_h(pred_cb[prev * RANK + r]) * hp[d * RANK + r]);
                out[j] = unary[d * 16 + j] + 0.75f * acc;
            }
        });

        float *d_hp = nullptr, *d_un = nullptr, *d_reach = nullptr, *d_fprob = nullptr;
        int32_t *d_cand = nullptr, *d_anc_tok = nullptr, *d_otok = nullptr, *d_opar = nullptr, *d_odep = nullptr, *d_ftok = nullptr;
        uint32_t* d_oanc = nullptr;
        uint16_t *d_pred = nullptr, *d_succ = nullptr;
        ck(cudaMalloc(&d_hp, hp.size() * 4), "m"); ck(cudaMalloc(&d_un, unary.size() * 4), "m");
        ck(cudaMalloc(&d_cand, cand.size() * 4), "m"); ck(cudaMalloc(&d_pred, pred_cb.size() * 2), "m");
        ck(cudaMalloc(&d_succ, succ_cb.size() * 2), "m"); ck(cudaMalloc(&d_anc_tok, 4), "m");
        ck(cudaMalloc(&d_otok, 32), "m"); ck(cudaMalloc(&d_opar, 32), "m"); ck(cudaMalloc(&d_odep, 32), "m");
        ck(cudaMalloc(&d_oanc, 32), "m"); ck(cudaMalloc(&d_reach, 32), "m");
        ck(cudaMalloc(&d_ftok, 32), "m"); ck(cudaMalloc(&d_fprob, 32), "m");
        ck(cudaMemcpy(d_hp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_un, unary.data(), unary.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_cand, cand.data(), cand.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_pred, pred_cb.data(), pred_cb.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_succ, succ_cb.data(), succ_cb.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_anc_tok, &anchor, 4, cudaMemcpyHostToDevice), "cp");

        df2_select_tree(d_hp, d_un, d_cand, d_pred, d_succ, RANK, ROWS, d_anc_tok,
                        d_otok, d_opar, d_odep, d_oanc, d_reach, d_ftok, d_fprob, st, false);
        ck(cudaStreamSynchronize(st), "sync");

        int32_t gtok[8], gpar[8], gdep[8];
        uint32_t ganc[8];
        float greach[8];
        ck(cudaMemcpy(gtok, d_otok, 32, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(gpar, d_opar, 32, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(gdep, d_odep, 32, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(ganc, d_oanc, 32, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(greach, d_reach, 32, cudaMemcpyDeviceToHost), "d2h");

        bool eq = true;
        float max_rerr = 0.0f;
        for (int u = 0; u < 8; ++u) {
            if (gtok[u] != ref.tok[u] || gpar[u] != ref.parent[u] || gdep[u] != ref.depth[u] || ganc[u] != ref.anc_mask[u])
                eq = false;
            max_rerr = std::max(max_rerr, std::fabs(greach[u] - ref.reach[u]));
        }
        std::printf("df2_select_tree BF16 parity: eq=%d max_reach_err=%.3e\n", eq ? 1 : 0, max_rerr);
        check(eq && max_rerr < 1e-5f, "df2_select_tree exact match vs host");

        // Test 1b: df2_logits_tail_sink exact FP64 parity + chimera crushing on low-score pool
        {
            constexpr int NV = 1024;
            std::vector<float> lg(ROWS * NV, -2.0f), tv(ROWS * 16, -2.0f);
            double ref_lzt[ROWS] = {};
            for (int r = 0; r < ROWS; ++r) {
                for (int v = 0; v < NV; ++v) lg[r * NV + v] = (v < 16) ? (3.0f - 0.1f * v) : (-0.5f + 0.001f * (v % 17));
                for (int j = 0; j < 16; ++j) tv[r * 16 + j] = lg[r * NV + j];
                double m = -1e30;
                for (int v = 16; v < NV; ++v) m = std::max(m, (double) lg[r * NV + v]);
                double sum = 0.0;
                for (int v = 16; v < NV; ++v) sum += std::exp((double) lg[r * NV + v] - m);
                ref_lzt[r] = m + std::log(sum);
            }
            float *d_lg = nullptr, *d_tv = nullptr, *d_lzt = nullptr;
            ck(cudaMalloc(&d_lg, lg.size() * 4), "m");
            ck(cudaMalloc(&d_tv, tv.size() * 4), "m");
            ck(cudaMalloc(&d_lzt, ROWS * 4), "m");
            ck(cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_tv, tv.data(), tv.size() * 4, cudaMemcpyHostToDevice), "cp");
            df2_logits_tail_sink(d_lg, NV, d_tv, ROWS, d_lzt, st);
            ck(cudaStreamSynchronize(st), "sync");
            float got_lzt[ROWS] = {};
            ck(cudaMemcpy(got_lzt, d_lzt, ROWS * 4, cudaMemcpyDeviceToHost), "d2h");
            double max_lzt_err = 0.0;
            for (int r = 0; r < ROWS; ++r) max_lzt_err = std::max(max_lzt_err, std::fabs((double) got_lzt[r] - ref_lzt[r]));
            std::printf("df2_logits_tail_sink parity: max_abs_err=%.3e (ref=%.3f)\n", max_lzt_err, ref_lzt[0]);
            check(max_lzt_err < 1e-3, "df2_logits_tail_sink matches FP64 excluded tail log-partition");
            float* d_pscr = nullptr;
            ck(cudaMalloc(&d_pscr, ROWS * 32 * 4), "m");
            df2_logits_tail_sink(d_lg, NV, d_tv, ROWS, d_lzt, st, d_pscr);
            ck(cudaStreamSynchronize(st), "sync");
            float got_lzt2[ROWS] = {};
            ck(cudaMemcpy(got_lzt2, d_lzt, ROWS * 4, cudaMemcpyDeviceToHost), "d2h");
            double max_lzt2_err = 0.0;
            for (int r = 0; r < ROWS; ++r) max_lzt2_err = std::max(max_lzt2_err, std::fabs((double) got_lzt2[r] - ref_lzt[r]));
            std::printf("df2_logits_tail_sink 2-stage (112-CTA) parity: max_abs_err=%.3e\n", max_lzt2_err);
            check(max_lzt2_err < 1e-3, "df2_logits_tail_sink 2-stage matches FP64 excluded tail log-partition");
            cudaFree(d_pscr);
            // Verify chimera crushing: when log_z_tail >> max(sc), reach[1] is crushed < 0.01
            float hi_lzt[ROWS];
            for (int r = 0; r < ROWS; ++r) hi_lzt[r] = 20.0f;
            ck(cudaMemcpy(d_lzt, hi_lzt, ROWS * 4, cudaMemcpyHostToDevice), "cp");
            df2_select_tree(d_hp, d_un, d_cand, d_pred, d_succ, RANK, ROWS, d_anc_tok,
                            d_otok, d_opar, d_odep, d_oanc, d_reach, d_ftok, d_fprob, st, false, d_lzt);
            ck(cudaStreamSynchronize(st), "sync");
            float crushed[8] = {};
            ck(cudaMemcpy(crushed, d_reach, 32, cudaMemcpyDeviceToHost), "d2h");
            check(crushed[1] < 0.01f, "df2_select_tree tail-mass sink crushes out-of-pool chimeras");
            // Test 1c: shift-invariance of unigram p_in_top16 under constant negative bilinear bias (-12.0)
            float mid_lzt[ROWS];
            for (int r = 0; r < ROWS; ++r) mid_lzt[r] = 1.0f;
            ck(cudaMemcpy(d_lzt, mid_lzt, ROWS * 4, cudaMemcpyHostToDevice), "cp");
            std::vector<float> hp_s = hp;
            std::vector<uint16_t> pred_s = pred_cb, succ_s = succ_cb;
            for (int d = 0; d < ROWS; ++d) hp_s[d * RANK + 0] = -12.0f;
            for (int v = 0; v < V; ++v) { pred_s[v * RANK + 0] = f32_to_bf16(1.0f); succ_s[v * RANK + 0] = f32_to_bf16(1.0f); }
            for (int d = 0; d < ROWS; ++d) hp[d * RANK + 0] = 0.0f;
            ck(cudaMemcpy(d_hp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_pred, pred_s.data(), pred_s.size() * 2, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_succ, succ_s.data(), succ_s.size() * 2, cudaMemcpyHostToDevice), "cp");
            df2_select_tree(d_hp, d_un, d_cand, d_pred, d_succ, RANK, ROWS, d_anc_tok,
                            d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, nullptr, st, false, d_lzt);
            ck(cudaStreamSynchronize(st), "sync");
            float reach_base[8] = {};
            ck(cudaMemcpy(reach_base, d_reach, 32, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(d_hp, hp_s.data(), hp_s.size() * 4, cudaMemcpyHostToDevice), "cp");
            df2_select_tree(d_hp, d_un, d_cand, d_pred, d_succ, RANK, ROWS, d_anc_tok,
                            d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, nullptr, st, false, d_lzt);
            ck(cudaStreamSynchronize(st), "sync");
            float reach_sh[8] = {};
            ck(cudaMemcpy(reach_sh, d_reach, 32, cudaMemcpyDeviceToHost), "d2h");
            float max_sh_err = 0.0f;
            for (int u = 0; u < 8; ++u) max_sh_err = std::max(max_sh_err, std::fabs(reach_sh[u] - reach_base[u]));
            std::printf("df2_select_tree sink shift-invariance (-12.0 bilinear offset): max_err=%.3e\n", max_sh_err);
            check(max_sh_err < 1e-5f, "df2_select_tree tail-mass sink is invariant to constant bilinear score offset");
            cudaFree(d_lg); cudaFree(d_tv); cudaFree(d_lzt);
        }
        cudaFree(d_hp); cudaFree(d_un); cudaFree(d_cand); cudaFree(d_pred); cudaFree(d_succ);
        cudaFree(d_anc_tok); cudaFree(d_otok); cudaFree(d_opar); cudaFree(d_odep);
        cudaFree(d_oanc); cudaFree(d_reach); cudaFree(d_ftok); cudaFree(d_fprob);
    }

    // ------------------------------------------------------------------------
    // Test 2 & 3: gdn_conv_l2_tree + gdn_tree_wy_norm + gdn_tree_commit_layers
    //             across ALL 4 topologies x {normal, extreme gate=-15, beta=2}
    // ------------------------------------------------------------------------
    constexpr int S = 128, HK = 16, HV = 32;
    constexpr int C = (2 * HK + HV) * S;  // 8192
    constexpr int VDIM = HV * S;          // 4096
    constexpr float EPS = 1e-6f;
    const int32_t TOPOS[4][8] = {
        {-1, 0, 1, 2, 3, 4, 5, 6},  // linear chain (depth 7)
        {-1, 0, 0, 0, 0, 0, 0, 0},  // 7-way star (depth 1)
        {-1, 0, 0, 1, 1, 2, 2, 3},  // binary tree (depth 3)
        {-1, 0, 1, 2, 0, 4, 1, 3},  // realistic UBTree
    };
    const char* TOPO_NAMES[4] = {"linear", "star", "binary", "ubtree"};

    float *d_state = nullptr, *d_hist = nullptr, *d_qkv = nullptr, *d_w = nullptr, *d_h = nullptr;
    float *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gam = nullptr, *d_y = nullptr, *d_y_lin = nullptr;
    int32_t *d_par = nullptr, *d_tc = nullptr;
    uint32_t* d_anc = nullptr;
    void* d_xq = nullptr;
    ck(cudaMalloc(&d_state, (size_t) S * HV * S * 4 + (size_t) C * 3 * 4), "m");
    d_hist = d_state + (size_t) S * HV * S;
    ck(cudaMalloc(&d_qkv, (size_t) 8 * C * 4), "m");
    ck(cudaMalloc(&d_w, (size_t) C * 4 * 4), "m");
    ck(cudaMalloc(&d_h, (size_t) 8 * C * 4), "m");
    ck(cudaMalloc(&d_gate, (size_t) 8 * HV * 4), "m");
    ck(cudaMalloc(&d_beta, (size_t) 8 * HV * 4), "m");
    ck(cudaMalloc(&d_z, (size_t) 8 * VDIM * 4), "m");
    ck(cudaMalloc(&d_gam, S * 4), "m");
    ck(cudaMalloc(&d_y, (size_t) 8 * VDIM * 4), "m");
    ck(cudaMalloc(&d_y_lin, (size_t) 8 * VDIM * 4), "m");
    ck(cudaMalloc(&d_par, 64), "m");
    ck(cudaMalloc(&d_anc, 32), "m");
    ck(cudaMalloc(&d_tc, 64), "m");
    ck(cudaMalloc(&d_xq, (size_t) 8 * (VDIM / 32) * 36), "m");

    std::vector<float> h_state((size_t) S * HV * S), h_hist((size_t) C * 3);
    std::vector<float> h_qkv((size_t) 8 * C), h_w((size_t) C * 4), h_h((size_t) 8 * C);
    std::vector<float> h_gate((size_t) 8 * HV), h_beta((size_t) 8 * HV), h_z((size_t) 8 * VDIM), h_gam(S);
    for (float& x : h_state) x = nd(rng) * 0.2f;
    for (float& x : h_hist) x = nd(rng) * 0.3f;
    for (float& x : h_qkv) x = nd(rng) * 0.4f;
    for (float& x : h_w) x = nd(rng) * 0.3f;
    for (float& x : h_z) x = nd(rng);
    for (float& x : h_gam) x = 0.5f + std::fabs(nd(rng));

    ck(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_gam, h_gam.data(), h_gam.size() * 4, cudaMemcpyHostToDevice), "cp");

    for (int regime = 0; regime < 2; ++regime) {
        std::uniform_real_distribution<float> gd(regime == 0 ? -1.5f : -15.0f, regime == 0 ? -0.02f : -0.001f);
        std::uniform_real_distribution<float> bd(0.05f, regime == 0 ? 0.95f : 1.99f);
        for (float& x : h_gate) x = gd(rng);
        for (float& x : h_beta) x = bd(rng);
        ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice), "cp");

        for (int ti = 0; ti < 4; ++ti) {
            uint32_t anc[8] = {};
            for (int u = 1; u < 8; ++u) anc[u] = anc[TOPOS[ti][u]] | (1u << TOPOS[ti][u]);
            ck(cudaMemcpy(d_state, h_state.data(), h_state.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_par, TOPOS[ti], 32, cudaMemcpyHostToDevice), "cp");
            int32_t h_dfs[8] = {};
            strata::spec::pack_tree_dfs_ops(TOPOS[ti], 8, h_dfs);
            ck(cudaMemcpy(d_par + 8, h_dfs, 32, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_anc, anc, 32, cudaMemcpyHostToDevice), "cp");

            // Conv1D + L2 tree kernel
            gdn_conv_l2_tree(d_hist, d_qkv, d_w, d_h, C, 2 * HK, EPS, 8, d_par, st);
            // Host-prepacked 0-ULP DFS split-8 kernel + QFUSE (production path!)
            gdn_tree_wy_norm(d_state, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y, HK, HV, 8, d_par, d_anc, st, d_xq, d_par + 8);
            ck(cudaStreamSynchronize(st), "sync");

            ck(cudaMemcpy(h_h.data(), d_h, h_h.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            std::vector<float> got_y((size_t) 8 * VDIM);
            ck(cudaMemcpy(got_y.data(), d_y, got_y.size() * 4, cudaMemcpyDeviceToHost), "d2h");

            // Verify state was NOT mutated by gdn_tree_wy_norm
            std::vector<float> st_after(h_state.size());
            ck(cudaMemcpy(st_after.data(), d_state, st_after.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            check(std::memcmp(st_after.data(), h_state.data(), h_state.size() * 4) == 0,
                  "gdn_tree_wy_norm: state must remain strictly read-only");

            std::vector<double> ref_y;
            std::vector<std::vector<double>> ref_snodes;
            gdn_tree_fp64_oracle(h_state, h_h, h_gate, h_beta, h_z, h_gam, EPS, HK, HV, 8, TOPOS[ti], ref_y, ref_snodes);
            double max_err = 0.0;
            for (size_t i = 0; i < got_y.size(); ++i)
                max_err = std::max(max_err, std::fabs((double) got_y[i] - ref_y[i]));
            std::printf("gdn_tree_wy [regime=%d topo=%-6s]: max_abs_err=%.3e\n", regime, TOPO_NAMES[ti], max_err);
            check(max_err < 2e-5, "gdn_tree_wy_norm within 2e-5 vs FP64 oracle");

            // On linear topology, also compare directly against existing gdn_step_norm_multi!
            if (ti == 0) {
                gdn_step_norm_multi(d_state, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y_lin, HK, HV, 8, nullptr, st, 0, nullptr);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> lin_y((size_t) 8 * VDIM);
                ck(cudaMemcpy(lin_y.data(), d_y_lin, lin_y.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                double diff_lin = 0.0;
                for (size_t i = 0; i < got_y.size(); ++i)
                    diff_lin = std::max(diff_lin, std::fabs((double) got_y[i] - (double) lin_y[i]));
                const bool exact_lin = (std::memcmp(got_y.data(), lin_y.data(), got_y.size() * 4) == 0);
                std::printf("  vs gdn_step_norm_multi [linear regime=%d]: max_diff=%.3e bitwise_exact=%d\n",
                            regime, diff_lin, exact_lin ? 1 : 0);
                check(exact_lin, "gdn_tree_dfs_split8 is 0-ULP bitwise identical to gdn_step_norm_multi on linear");
                if (regime == 0) {
                    float* d_h_ref = nullptr;
                    ck(cudaMalloc(&d_h_ref, (size_t) 8 * C * 4), "m");
                    gdn_conv_l2_multi(d_state + (size_t) S * HV * S, d_qkv, d_w, d_h_ref, C, 2 * HK, EPS, 8, st, 0, false);
                    ck(cudaStreamSynchronize(st), "sync");
                    std::vector<float> h_ref((size_t) 8 * C);
                    ck(cudaMemcpy(h_ref.data(), d_h_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                    const bool conv_exact = (std::memcmp(h_h.data(), h_ref.data(), h_h.size() * 4) == 0);
                    std::printf("  gdn_conv_l2_tree vs gdn_conv_l2_multi [linear]: bitwise_exact=%d\n", conv_exact ? 1 : 0);
                    check(conv_exact, "gdn_conv_l2_tree is 0-ULP bitwise identical to gdn_conv_l2_multi on linear");
                    cudaFree(d_h_ref);
                }
            }

            // Test gdn_tree_commit_layers along non-linear path on ubtree: [0, 4, 5]
            if (ti == 3 && regime == 0) {
                const int32_t tc[16] = {3, 100, 0, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                ck(cudaMemcpy(d_tc, tc, 64, cudaMemcpyHostToDevice), "cp");
                gdn_tree_commit_layers(d_state, (int64_t) S * HV * S + (int64_t) C * 3, (int64_t) S * HV * S,
                                       d_qkv, (int64_t) 8 * C, d_h, (int64_t) 8 * C, d_gate, d_beta, (int64_t) 8 * HV,
                                       C, HK, HV, 1, d_tc, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> committed_s(h_state.size());
                ck(cudaMemcpy(committed_s.data(), d_state, committed_s.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                double s_err = 0.0;
                for (size_t i = 0; i < committed_s.size(); ++i)
                    s_err = std::max(s_err, std::fabs((double) committed_s[i] - ref_snodes[5][i]));
                std::printf("gdn_tree_commit_layers [path 0->4->5]: max_state_err=%.3e\n", s_err);
                check(s_err < 2e-5, "gdn_tree_commit_layers matches FP64 oracle at node 5");
            }
            if ((ti == 2 || ti == 3) && regime == 0) {
                float *d_hp = nullptr, *d_gp = nullptr, *d_bp = nullptr, *d_zp = nullptr;
                ck(cudaMalloc(&d_hp, (size_t) 8 * C * 4), "m");
                ck(cudaMalloc(&d_gp, (size_t) 8 * HV * 4), "m");
                ck(cudaMalloc(&d_bp, (size_t) 8 * HV * 4), "m");
                ck(cudaMalloc(&d_zp, (size_t) 8 * VDIM * 4), "m");
                ck(cudaMemcpy(d_state, h_state.data(), h_state.size() * 4, cudaMemcpyHostToDevice), "cp");
                bool all_nodes_exact = true;
                for (int u = 0; u < 8; ++u) {
                    int path[8], len = 0, cur = u;
                    while (cur >= 0) { path[len++] = cur; cur = TOPOS[ti][cur]; }
                    std::reverse(path, path + len);
                    std::vector<float> ph((size_t) len * C), pg((size_t) len * HV), pb((size_t) len * HV), pz((size_t) len * VDIM);
                    for (int k = 0; k < len; ++k) {
                        const int nd = path[k];
                        std::memcpy(ph.data() + (size_t) k * C, h_h.data() + (size_t) nd * C, (size_t) C * 4);
                        std::memcpy(pg.data() + (size_t) k * HV, h_gate.data() + (size_t) nd * HV, (size_t) HV * 4);
                        std::memcpy(pb.data() + (size_t) k * HV, h_beta.data() + (size_t) nd * HV, (size_t) HV * 4);
                        std::memcpy(pz.data() + (size_t) k * VDIM, h_z.data() + (size_t) nd * VDIM, (size_t) VDIM * 4);
                    }
                    ck(cudaMemcpy(d_hp, ph.data(), ph.size() * 4, cudaMemcpyHostToDevice), "cp");
                    ck(cudaMemcpy(d_gp, pg.data(), pg.size() * 4, cudaMemcpyHostToDevice), "cp");
                    ck(cudaMemcpy(d_bp, pb.data(), pb.size() * 4, cudaMemcpyHostToDevice), "cp");
                    ck(cudaMemcpy(d_zp, pz.data(), pz.size() * 4, cudaMemcpyHostToDevice), "cp");
                    gdn_step_norm_multi(d_state, d_hp, C, d_gp, d_bp, d_zp, d_gam, EPS, d_y_lin, HK, HV, len, nullptr, st, 0, nullptr);
                    ck(cudaStreamSynchronize(st), "sync");
                    std::vector<float> py((size_t) len * VDIM);
                    ck(cudaMemcpy(py.data(), d_y_lin, py.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                    if (std::memcmp(got_y.data() + (size_t) u * VDIM, py.data() + (size_t) (len - 1) * VDIM, (size_t) VDIM * 4) != 0)
                        all_nodes_exact = false;
                }
                std::printf("  gdn_tree_dfs_split8 [%s] all 8 root->u paths vs gdn_step_norm_multi: bitwise_exact=%d\n",
                            TOPO_NAMES[ti], all_nodes_exact ? 1 : 0);
                check(all_nodes_exact, "gdn_tree_dfs_split8 is 0-ULP bitwise exact on every node of branching tree");
                cudaFree(d_hp); cudaFree(d_gp); cudaFree(d_bp); cudaFree(d_zp);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Test 4: qsa_tree_append_ancestors parity (short & capped context)
    // ------------------------------------------------------------------------
    {
        constexpr int64_t CAP = 2048;
        int32_t *d_sel = nullptr, *d_sin = nullptr, *d_sout = nullptr;
        ck(cudaMalloc(&d_sel, (size_t) 8 * CAP * 4), "m");
        ck(cudaMalloc(&d_sin, 8 * kStepCount * 4), "m");
        ck(cudaMalloc(&d_sout, 8 * kStepCount * 4), "m");
        std::vector<int32_t> h_sel((size_t) 8 * CAP, -1);
        std::vector<int32_t> h_sin(8 * kStepCount, 0);
        const int32_t pos0 = 50;
        for (int u = 0; u < 8; ++u) {
            h_sin[u * kStepCount + kStepPos] = pos0 + u;
            h_sin[u * kStepCount + kStepNKv] = pos0;
            h_sin[u * kStepCount + kStepNBid] = pos0 / 4;
            h_sin[u * kStepCount + kStepWidth] = pos0;
            for (int j = 0; j < pos0; ++j) h_sel[(size_t) u * CAP + j] = j;
        }
        uint32_t anc[8] = {};
        for (int u = 1; u < 8; ++u) anc[u] = anc[TOPOS[3][u]] | (1u << TOPOS[3][u]);
        ck(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_anc, anc, 32, cudaMemcpyHostToDevice), "cp");

        qsa_tree_append_ancestors(d_sel, d_sin, d_sout, d_anc, 8, CAP, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<int32_t> g_sel((size_t) 8 * CAP), g_sout(8 * kStepCount), g_sin(8 * kStepCount);
        ck(cudaMemcpy(g_sel.data(), d_sel, g_sel.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(g_sout.data(), d_sout, g_sout.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(g_sin.data(), d_sin, g_sin.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        check(g_sin == h_sin, "qsa_tree_append_ancestors leaves step_in immutable");
        // Node 5 in ubtree [-1, 0, 1, 2, 0, 4, 1, 3] has ancestors {0, 4} + self {5} -> cells 50, 54, 55
        check(g_sout[5 * kStepCount + kStepWidth] == pos0 + 3, "qsa_tree_append_ancestors node 5 width == pos0 + 3");
        check(g_sel[5 * CAP + pos0 + 0] == 50 && g_sel[5 * CAP + pos0 + 1] == 54 && g_sel[5 * CAP + pos0 + 2] == 55,
              "qsa_tree_append_ancestors node 5 exact sorted ancestor cell IDs [50, 54, 55]");
        cudaFree(d_sel); cudaFree(d_sin); cudaFree(d_sout);
    }


    // ------------------------------------------------------------------------
    // Test 5: native_ple_postops_tree_snap parity (linear + ubtree, read-only history)
    // ------------------------------------------------------------------------
    {
        constexpr int PN = strata::core::kCompiledGeometry.n_embd;
        constexpr int PH = strata::core::kCompiledGeometry.hc;
        constexpr int PD = PN * PH;
        constexpr int PHIST = NG_HIST;
        constexpr int PT = 8;

        std::mt19937 prng(20261205);
        std::uniform_real_distribution<float> pdist(-0.8f, 0.8f);
        std::vector<float> h_key0(PT * PD), h_hid0(PT * PD), h_val0(PT * PN);
        std::vector<float> h_hist0(PD * PHIST), h_nk(PD), h_nq(PD), h_nc(PD);
        std::vector<uint16_t> h_cw(PD * 4);
        for (float& x : h_key0) x = pdist(prng);
        for (float& x : h_hid0) x = pdist(prng);
        for (float& x : h_val0) x = pdist(prng);
        for (float& x : h_hist0) x = pdist(prng);
        for (float& x : h_nk) x = 0.5f + std::fabs(pdist(prng));
        for (float& x : h_nq) x = 0.5f + std::fabs(pdist(prng));
        for (float& x : h_nc) x = 0.5f + std::fabs(pdist(prng));
        for (uint16_t& w : h_cw) w = __half_as_ushort(__float2half(pdist(prng) * 0.4f));

        float *d_pk = nullptr, *d_phid = nullptr, *d_pval = nullptr, *d_phist = nullptr;
        float *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
        uint16_t* d_cw = nullptr;
        float *d_qn = nullptr, *d_gated = nullptr, *d_pgate = nullptr, *d_psnap = nullptr;
        ck(cudaMalloc(&d_pk, h_key0.size() * 4), "m");
        ck(cudaMalloc(&d_phid, h_hid0.size() * 4), "m");
        ck(cudaMalloc(&d_pval, h_val0.size() * 4), "m");
        ck(cudaMalloc(&d_phist, h_hist0.size() * 4), "m");
        ck(cudaMalloc(&d_nk, h_nk.size() * 4), "m");
        ck(cudaMalloc(&d_nq, h_nq.size() * 4), "m");
        ck(cudaMalloc(&d_nc, h_nc.size() * 4), "m");
        ck(cudaMalloc(&d_cw, h_cw.size() * 2), "m");
        ck(cudaMalloc(&d_qn, h_key0.size() * 4), "m");
        ck(cudaMalloc(&d_gated, h_key0.size() * 4), "m");
        ck(cudaMalloc(&d_pgate, PT * PH * 4), "m");
        ck(cudaMalloc(&d_psnap, (size_t) PT * PD * PHIST * 4), "m");

        ck(cudaMemcpy(d_pval, h_val0.data(), h_val0.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice), "cp");

        PleWeights pw{};
        pw.norm_key = d_nk;
        pw.norm_query = d_nq;
        pw.norm_conv = d_nc;
        pw.conv1d_f16 = d_cw;

        const int ple_topos[2] = {0, 3};  // linear and ubtree
        for (int ti : ple_topos) {
            ck(cudaMemcpy(d_pk, h_key0.data(), h_key0.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_phid, h_hid0.data(), h_hid0.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_phist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_par, TOPOS[ti], PT * 4, cudaMemcpyHostToDevice), "cp");

            native_ple_postops_tree_snap(d_pk, d_phid, d_pval, d_phist, pw,
                                         d_qn, d_gated, d_pgate, PT, d_par, d_psnap, st);
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> g_hid(h_hid0.size()), g_snap((size_t) PT * PD * PHIST), g_hist(h_hist0.size());
            ck(cudaMemcpy(g_hid.data(), d_phid, g_hid.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(g_snap.data(), d_psnap, g_snap.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(g_hist.data(), d_phist, g_hist.size() * 4, cudaMemcpyDeviceToHost), "d2h");

            check(std::memcmp(g_hist.data(), h_hist0.data(), g_hist.size() * 4) == 0,
                  "native_ple_postops_tree_snap leaves history strictly read-only");

            // FP64 sequential per-node oracle along root-to-u path
            std::vector<double> norm_all(PT * PD), gated_all(PT * PD);
            const double inv_sq = 1.0 / std::sqrt(double(PN));
            for (int u = 0; u < PT; ++u) {
                double g_u[PH];
                for (int h = 0; h < PH; ++h) {
                    double sk = 0.0, sq = 0.0;
                    for (int d = 0; d < PN; ++d) {
                        const double kv = h_key0[(size_t) u * PD + h * PN + d];
                        const double qv = h_hid0[(size_t) u * PD + h * PN + d];
                        sk += kv * kv;
                        sq += qv * qv;
                    }
                    const double rsk = 1.0 / std::sqrt(sk / PN + double(NG_RMS_EPS));
                    const double rsq = 1.0 / std::sqrt(sq / PN + double(NG_RMS_EPS));
                    double dot = 0.0;
                    for (int d = 0; d < PN; ++d) {
                        const double kn = rsk * h_key0[(size_t) u * PD + h * PN + d] * h_nk[h * PN + d];
                        const double qn = rsq * h_hid0[(size_t) u * PD + h * PN + d] * h_nq[h * PN + d];
                        dot += kn * qn;
                    }
                    const double sc = inv_sq * dot;
                    const double mag = std::sqrt(std::max(std::fabs(sc), 1e-6));
                    const double sgn = (sc > 0.0) ? 1.0 : ((sc < 0.0) ? -1.0 : 0.0);
                    g_u[h] = 1.0 / (1.0 + std::exp(-sgn * mag));
                    double sg = 0.0;
                    for (int d = 0; d < PN; ++d) {
                        const double gv = double(h_val0[(size_t) u * PN + d]) * g_u[h];
                        gated_all[(size_t) u * PD + h * PN + d] = gv;
                        sg += gv * gv;
                    }
                    const double rsg = 1.0 / std::sqrt(sg / PN + double(NG_RMS_EPS));
                    for (int d = 0; d < PN; ++d) {
                        norm_all[(size_t) u * PD + h * PN + d] =
                            rsg * gated_all[(size_t) u * PD + h * PN + d] * h_nc[h * PN + d];
                    }
                }
            }
            double max_hid_err = 0.0, max_snap_err = 0.0;
            for (int u = 0; u < PT; ++u) {
                int anc[PT], len = 0, cur = u;
                while (cur >= 0) { anc[len++] = cur; cur = TOPOS[ti][cur]; }
                std::reverse(anc, anc + len);
                const int depth = len - 1;
                for (int c = 0; c < PD; ++c) {
                    double sum = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const int p = depth - PHIST + 3 * k;
                        const double x = (p >= 0) ? norm_all[(size_t) anc[p] * PD + c]
                                                  : double(h_hist0[(size_t) c * PHIST + (PHIST + p)]);
                        const double wk = double(__half2float(__ushort_as_half(h_cw[c * 4 + k])));
                        sum += x * wk;
                    }
                    const double act = sum / (1.0 + std::exp(-sum));
                    const double ref_h = double(h_hid0[(size_t) u * PD + c]) + gated_all[(size_t) u * PD + c] + act;
                    max_hid_err = std::max(max_hid_err, std::fabs(double(g_hid[(size_t) u * PD + c]) - ref_h));
                    for (int r = 0; r < PHIST; ++r) {
                        const int p = r + depth + 1 - PHIST;
                        const double ref_s = (p >= 0) ? norm_all[(size_t) anc[p] * PD + c]
                                                      : double(h_hist0[(size_t) c * PHIST + (r + depth + 1)]);
                        max_snap_err = std::max(
                            max_snap_err,
                            std::fabs(double(g_snap[(size_t) u * PHIST * PD + (size_t) c * PHIST + r]) - ref_s));
                    }
                }
            }
            std::printf("  native_ple_postops_tree_snap [%s] max_hid_err=%.3e max_snap_err=%.3e\n",
                        TOPO_NAMES[ti], max_hid_err, max_snap_err);
            check(max_hid_err < 2e-5 && max_snap_err < 2e-5,
                  "native_ple_postops_tree_snap matches FP64 sequential PLE oracle (<2e-5)");
            if (ti == 0) {
                float *d_bhid = nullptr, *d_bhist = nullptr, *d_bsnap = nullptr, *d_bpk = nullptr;
                ck(cudaMalloc(&d_bhid, h_hid0.size() * 4), "m");
                ck(cudaMalloc(&d_bhist, h_hist0.size() * 4), "m");
                ck(cudaMalloc(&d_bsnap, (size_t) PT * PD * PHIST * 4), "m");
                ck(cudaMalloc(&d_bpk, h_key0.size() * 4), "m");
                ck(cudaMemcpy(d_bhid, h_hid0.data(), h_hid0.size() * 4, cudaMemcpyHostToDevice), "cp");
                ck(cudaMemcpy(d_bhist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice), "cp");
                ck(cudaMemcpy(d_bpk, h_key0.data(), h_key0.size() * 4, cudaMemcpyHostToDevice), "cp");
                native_ple_postops_batch_snap(d_bpk, d_bhid, d_pval, d_bhist, pw, d_qn, d_gated, d_pgate, PT, d_bsnap, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> b_hid(h_hid0.size()), b_snap((size_t) PT * PD * PHIST);
                ck(cudaMemcpy(b_hid.data(), d_bhid, b_hid.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(b_snap.data(), d_bsnap, b_snap.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                const bool bit_hid = (std::memcmp(g_hid.data(), b_hid.data(), b_hid.size() * 4) == 0);
                const bool bit_snap = (std::memcmp(g_snap.data(), b_snap.data(), b_snap.size() * 4) == 0);
                std::printf("  native_ple_postops_tree_snap vs batch_snap [linear]: bitwise_hid=%d bitwise_snap=%d\n",
                            bit_hid ? 1 : 0, bit_snap ? 1 : 0);
                check(bit_hid && bit_snap, "native_ple_postops_tree_snap is 0-ULP bitwise identical to batch_snap on linear");
                cudaFree(d_bhid); cudaFree(d_bhist); cudaFree(d_bsnap); cudaFree(d_bpk);
            }
        }
        cudaFree(d_pk); cudaFree(d_phid); cudaFree(d_pval); cudaFree(d_phist);
        cudaFree(d_nk); cudaFree(d_nq); cudaFree(d_nc); cudaFree(d_cw);
        cudaFree(d_qn); cudaFree(d_gated); cudaFree(d_pgate); cudaFree(d_psnap);
    }

    // ------------------------------------------------------------------------
    // Test 6: gdn_tree_wy_norm QFUSE Q8_1 bitwise parity vs native_quantize_q8_1 (T={2,3,5,7,8})
    // ------------------------------------------------------------------------
    {
        const int ts[5] = {2, 3, 5, 7, 8};
        void* d_xq_ref = nullptr;
        const size_t q8_row_bytes = (size_t) (VDIM / 32) * 36;
        ck(cudaMalloc(&d_xq_ref, 8 * q8_row_bytes), "m");
        for (int ti = 0; ti < 5; ++ti) {
            const int Tq = ts[ti];
            uint32_t anc[8] = {};
            for (int u = 1; u < Tq; ++u) anc[u] = anc[TOPOS[3][u]] | (1u << TOPOS[3][u]);
            int32_t h_dfs6[8] = {};
            strata::spec::pack_tree_dfs_ops(TOPOS[3], Tq, h_dfs6);
            ck(cudaMemcpy(d_par, TOPOS[3], 32, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_par + 8, h_dfs6, 32, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_anc, anc, 32, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemset(d_xq, 0xA5, (size_t) Tq * q8_row_bytes), "ms");
            ck(cudaMemset(d_xq_ref, 0x5A, (size_t) Tq * q8_row_bytes), "ms");
            gdn_tree_wy_norm(d_state, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y, HK, HV, Tq, d_par, d_anc, st, d_xq, d_par + 8);
            native_quantize_q8_1(d_y, d_xq_ref, VDIM, Tq, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<uint8_t> got((size_t) Tq * q8_row_bytes), ref((size_t) Tq * q8_row_bytes);
            ck(cudaMemcpy(got.data(), d_xq, got.size(), cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(ref.data(), d_xq_ref, ref.size(), cudaMemcpyDeviceToHost), "d2h");
            const bool exact_q8 = (std::memcmp(got.data(), ref.data(), got.size()) == 0);
            std::printf("  gdn_tree_wy_norm QFUSE Q8_1 [T=%d]: bitwise_exact=%d\n", Tq, exact_q8 ? 1 : 0);
            check(exact_q8, "gdn_tree_wy_norm QFUSE Q8_1 bitwise identical to native_quantize_q8_1");
        }
        cudaFree(d_xq_ref);
    }

    // ------------------------------------------------------------------------
    // Test 7: qsa_tree_compact_kv_layers (all 4 KV modes + cross-page + reversed page_table + host mirror)
    //         + qsa_tree_compact_idx_raw_layers + tap_tree_compact (100% bitwise memcmp == 0)
    // ------------------------------------------------------------------------
    {
        QsaShapes qs{};
        qs.n_head_kv = 4;
        qs.head_dim = 256;
        qs.page_size = 32;
        const int n_pages = 4;
        const int n_layers = 4;  // one per KV mode: 0=FP16, 1=INT8, 2=Q4_0, 3=K8V4
        const int32_t pt_host[n_pages] = {3, 1, 2, 0};  // non-identity reversed page table
        const int32_t pos0 = 29;                        // crosses page boundary 31->32 inside [29..36]!
        const int32_t path[4] = {0, 2, 5, 7};           // non-linear accepted path (n_keep=4)
        const int32_t tc_host[16] = {4, pos0, path[0], path[1], path[2], path[3], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        ck(cudaMemcpy(d_tc, tc_host, 64, cudaMemcpyHostToDevice), "cp");

        int32_t* d_pt = nullptr;
        ck(cudaMalloc(&d_pt, sizeof(pt_host)), "m");
        ck(cudaMemcpy(d_pt, pt_host, sizeof(pt_host), cudaMemcpyHostToDevice), "cp");

        const int64_t rows_tot = (int64_t) n_pages * qs.n_head_kv * qs.page_size;
        const int64_t groups = qs.head_dim / 64;
        const int64_t q4_bytes = (qs.head_dim / 32) * 18;

        QsaTreeKvLayers kvl{};
        std::vector<uint16_t> h0_k(rows_tot * qs.head_dim), h0_v(rows_tot * qs.head_dim);
        std::vector<int8_t> h1_k(rows_tot * qs.head_dim), h1_v(rows_tot * qs.head_dim);
        std::vector<uint16_t> h1_ks(rows_tot * groups), h1_vs(rows_tot * groups);
        std::vector<uint8_t> h2_k(rows_tot * q4_bytes), h2_v(rows_tot * q4_bytes);
        std::vector<int8_t> h3_k(rows_tot * qs.head_dim);
        std::vector<uint16_t> h3_ks(rows_tot * groups);
        std::vector<uint8_t> h3_v(rows_tot * q4_bytes);
        auto fill_u16 = [&](std::vector<uint16_t>& v, uint32_t seed) {
            for (size_t i = 0; i < v.size(); ++i) v[i] = (uint16_t) ((i * 2654435761u + seed) >> 16);
        };
        auto fill_i8 = [&](std::vector<int8_t>& v, uint32_t seed) {
            for (size_t i = 0; i < v.size(); ++i) v[i] = (int8_t) ((i * 1103515245u + seed) >> 24);
        };
        auto fill_u8 = [&](std::vector<uint8_t>& v, uint32_t seed) {
            for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) ((i * 2246822519u + seed) >> 24);
        };
        fill_u16(h0_k, 11); fill_u16(h0_v, 22);
        fill_i8(h1_k, 33); fill_i8(h1_v, 44); fill_u16(h1_ks, 55); fill_u16(h1_vs, 66);
        fill_u8(h2_k, 77); fill_u8(h2_v, 88);
        fill_i8(h3_k, 99); fill_u16(h3_ks, 101); fill_u8(h3_v, 102);

        uint16_t *d0_k = nullptr, *d0_v = nullptr, *hm0_k = nullptr, *hm0_v = nullptr;
        int8_t *d1_k = nullptr, *d1_v = nullptr, *hm1_k = nullptr, *hm1_v = nullptr;
        uint16_t *d1_ks = nullptr, *d1_vs = nullptr, *hm1_ks = nullptr, *hm1_vs = nullptr;
        uint8_t *d2_k = nullptr, *d2_v = nullptr, *hm2_k = nullptr, *hm2_v = nullptr;
        int8_t *d3_k = nullptr, *hm3_k = nullptr;
        uint16_t *d3_ks = nullptr, *hm3_ks = nullptr;
        uint8_t *d3_v = nullptr, *hm3_v = nullptr;

        ck(cudaMalloc(&d0_k, h0_k.size() * 2), "m"); ck(cudaMalloc(&d0_v, h0_v.size() * 2), "m");
        ck(cudaMalloc(&hm0_k, h0_k.size() * 2), "m"); ck(cudaMalloc(&hm0_v, h0_v.size() * 2), "m");
        ck(cudaMalloc(&d1_k, h1_k.size()), "m"); ck(cudaMalloc(&d1_v, h1_v.size()), "m");
        ck(cudaMalloc(&hm1_k, h1_k.size()), "m"); ck(cudaMalloc(&hm1_v, h1_v.size()), "m");
        ck(cudaMalloc(&d1_ks, h1_ks.size() * 2), "m"); ck(cudaMalloc(&d1_vs, h1_vs.size() * 2), "m");
        ck(cudaMalloc(&hm1_ks, h1_ks.size() * 2), "m"); ck(cudaMalloc(&hm1_vs, h1_vs.size() * 2), "m");
        ck(cudaMalloc(&d2_k, h2_k.size()), "m"); ck(cudaMalloc(&d2_v, h2_v.size()), "m");
        ck(cudaMalloc(&hm2_k, h2_k.size()), "m"); ck(cudaMalloc(&hm2_v, h2_v.size()), "m");
        ck(cudaMalloc(&d3_k, h3_k.size()), "m"); ck(cudaMalloc(&hm3_k, h3_k.size()), "m");
        ck(cudaMalloc(&d3_ks, h3_ks.size() * 2), "m"); ck(cudaMalloc(&hm3_ks, h3_ks.size() * 2), "m");
        ck(cudaMalloc(&d3_v, h3_v.size()), "m"); ck(cudaMalloc(&hm3_v, h3_v.size()), "m");

        ck(cudaMemcpy(d0_k, h0_k.data(), h0_k.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d0_v, h0_v.data(), h0_v.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm0_k, h0_k.data(), h0_k.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm0_v, h0_v.data(), h0_v.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d1_k, h1_k.data(), h1_k.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d1_v, h1_v.data(), h1_v.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm1_k, h1_k.data(), h1_k.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm1_v, h1_v.data(), h1_v.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d1_ks, h1_ks.data(), h1_ks.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d1_vs, h1_vs.data(), h1_vs.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm1_ks, h1_ks.data(), h1_ks.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm1_vs, h1_vs.data(), h1_vs.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d2_k, h2_k.data(), h2_k.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d2_v, h2_v.data(), h2_v.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm2_k, h2_k.data(), h2_k.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm2_v, h2_v.data(), h2_v.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d3_k, h3_k.data(), h3_k.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm3_k, h3_k.data(), h3_k.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d3_ks, h3_ks.data(), h3_ks.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm3_ks, h3_ks.data(), h3_ks.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d3_v, h3_v.data(), h3_v.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(hm3_v, h3_v.data(), h3_v.size(), cudaMemcpyHostToDevice), "cp");

        kvl.mode[0] = 0; kvl.k_pool[0] = d0_k; kvl.v_pool[0] = d0_v; kvl.page_table[0] = d_pt;
        kvl.host[0].k_pool = hm0_k; kvl.host[0].v_pool = hm0_v;
        kvl.mode[1] = 1; kvl.k_q[1] = d1_k; kvl.v_q[1] = d1_v; kvl.k_scale[1] = d1_ks; kvl.v_scale[1] = d1_vs; kvl.page_table[1] = d_pt;
        kvl.host[1].k_q = hm1_k; kvl.host[1].v_q = hm1_v; kvl.host[1].k_scale = hm1_ks; kvl.host[1].v_scale = hm1_vs;
        kvl.mode[2] = 2; kvl.k_q4[2] = d2_k; kvl.v_q4[2] = d2_v; kvl.page_table[2] = d_pt;
        kvl.host[2].k_q4 = hm2_k; kvl.host[2].v_q4 = hm2_v;
        kvl.mode[3] = 3; kvl.k_q[3] = d3_k; kvl.k_scale[3] = d3_ks; kvl.v_q4[3] = d3_v; kvl.page_table[3] = d_pt;
        kvl.host[3].k_q = hm3_k; kvl.host[3].k_scale = hm3_ks; kvl.host[3].v_q4 = hm3_v;

        qsa_tree_compact_kv_layers(kvl, n_layers, qs, d_tc, st);
        ck(cudaStreamSynchronize(st), "sync");

        auto ref_compact = [&](auto& dev_ref, auto& host_ref, int64_t row_elems) {
            for (int k = 1; k < 4; ++k) {
                const int p_src = pos0 + path[k], p_dst = pos0 + k;
                const int sb = p_src / (int) qs.page_size, so = p_src % (int) qs.page_size;
                const int db = p_dst / (int) qs.page_size, doff = p_dst % (int) qs.page_size;
                const int ps = pt_host[sb], pd = pt_host[db];
                for (int h = 0; h < (int) qs.n_head_kv; ++h) {
                    const int64_t rs = ((int64_t) ps * qs.n_head_kv + h) * qs.page_size + so;
                    const int64_t rd = ((int64_t) pd * qs.n_head_kv + h) * qs.page_size + doff;
                    const int64_t hrs = ((int64_t) sb * qs.n_head_kv + h) * qs.page_size + so;
                    const int64_t hrd = ((int64_t) db * qs.n_head_kv + h) * qs.page_size + doff;
                    for (int64_t i = 0; i < row_elems; ++i) {
                        dev_ref[(size_t) (rd * row_elems + i)] = dev_ref[(size_t) (rs * row_elems + i)];
                        host_ref[(size_t) (hrd * row_elems + i)] = host_ref[(size_t) (hrs * row_elems + i)];
                    }
                }
            }
        };
        auto r0_k = h0_k, rh0_k = h0_k, r0_v = h0_v, rh0_v = h0_v;
        auto r1_k = h1_k, rh1_k = h1_k, r1_v = h1_v, rh1_v = h1_v;
        auto r1_ks = h1_ks, rh1_ks = h1_ks, r1_vs = h1_vs, rh1_vs = h1_vs;
        auto r2_k = h2_k, rh2_k = h2_k, r2_v = h2_v, rh2_v = h2_v;
        auto r3_k = h3_k, rh3_k = h3_k; auto r3_ks = h3_ks, rh3_ks = h3_ks; auto r3_v = h3_v, rh3_v = h3_v;
        ref_compact(r0_k, rh0_k, qs.head_dim); ref_compact(r0_v, rh0_v, qs.head_dim);
        ref_compact(r1_k, rh1_k, qs.head_dim); ref_compact(r1_v, rh1_v, qs.head_dim);
        ref_compact(r1_ks, rh1_ks, groups); ref_compact(r1_vs, rh1_vs, groups);
        ref_compact(r2_k, rh2_k, q4_bytes); ref_compact(r2_v, rh2_v, q4_bytes);
        ref_compact(r3_k, rh3_k, qs.head_dim); ref_compact(r3_ks, rh3_ks, groups); ref_compact(r3_v, rh3_v, q4_bytes);

        auto eq_dev = [&](const auto* dptr, const auto& ref) -> bool {
            using T_ = typename std::decay<decltype(ref[0])>::type;
            std::vector<T_> got(ref.size());
            ck(cudaMemcpy(got.data(), dptr, ref.size() * sizeof(T_), cudaMemcpyDeviceToHost), "d2h");
            return std::memcmp(got.data(), ref.data(), ref.size() * sizeof(T_)) == 0;
        };
        const bool ok_m0 = eq_dev(d0_k, r0_k) && eq_dev(d0_v, r0_v) && eq_dev(hm0_k, rh0_k) && eq_dev(hm0_v, rh0_v);
        const bool ok_m1 = eq_dev(d1_k, r1_k) && eq_dev(d1_v, r1_v) && eq_dev(d1_ks, r1_ks) && eq_dev(d1_vs, r1_vs) &&
                           eq_dev(hm1_k, rh1_k) && eq_dev(hm1_v, rh1_v) && eq_dev(hm1_ks, rh1_ks) && eq_dev(hm1_vs, rh1_vs);
        const bool ok_m2 = eq_dev(d2_k, r2_k) && eq_dev(d2_v, r2_v) && eq_dev(hm2_k, rh2_k) && eq_dev(hm2_v, rh2_v);
        const bool ok_m3 = eq_dev(d3_k, r3_k) && eq_dev(d3_ks, r3_ks) && eq_dev(d3_v, r3_v) &&
                           eq_dev(hm3_k, rh3_k) && eq_dev(hm3_ks, rh3_ks) && eq_dev(hm3_v, rh3_v);
        std::printf("  qsa_tree_compact_kv_layers [cross-page pos0=%d reversed-pt]: FP16=%d INT8=%d Q4_0=%d K8V4=%d\n",
                    pos0, ok_m0 ? 1 : 0, ok_m1 ? 1 : 0, ok_m2 ? 1 : 0, ok_m3 ? 1 : 0);
        check(ok_m0 && ok_m1 && ok_m2 && ok_m3, "qsa_tree_compact_kv_layers bitwise exact across all 4 KV modes + host mirror");

        constexpr int ID_L = 3, ID_MT = 8, ID_D = 96;
        constexpr int64_t TAP_F = 300;
        std::vector<float> h_idx((size_t) ID_L * ID_MT * ID_D), h_tap((size_t) ID_MT * TAP_F);
        for (size_t i = 0; i < h_idx.size(); ++i) h_idx[i] = (float) (i + 1) * 0.25f;
        for (size_t i = 0; i < h_tap.size(); ++i) h_tap[i] = (float) (i + 7) * 0.125f;
        float *d_idx = nullptr, *d_tap = nullptr;
        ck(cudaMalloc(&d_idx, h_idx.size() * 4), "m"); ck(cudaMalloc(&d_tap, h_tap.size() * 4), "m");
        ck(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_tap, h_tap.data(), h_tap.size() * 4, cudaMemcpyHostToDevice), "cp");
        qsa_tree_compact_idx_raw_layers(d_idx, ID_MT * ID_D, ID_D, ID_L, d_tc, st);
        tap_tree_compact(d_tap, TAP_F, d_tc, st);
        ck(cudaStreamSynchronize(st), "sync");
        for (int l = 0; l < ID_L; ++l)
            for (int k = 1; k < 4; ++k)
                for (int d = 0; d < ID_D; ++d)
                    h_idx[(size_t) l * ID_MT * ID_D + (size_t) k * ID_D + d] =
                        h_idx[(size_t) l * ID_MT * ID_D + (size_t) path[k] * ID_D + d];
        for (int k = 1; k < 4; ++k)
            for (int64_t i = 0; i < TAP_F; ++i)
                h_tap[(size_t) k * TAP_F + i] = h_tap[(size_t) path[k] * TAP_F + i];
        const bool ok_idx = eq_dev(d_idx, h_idx);
        const bool ok_tap = eq_dev(d_tap, h_tap);
        std::printf("  qsa_tree_compact_idx_raw_layers=%d tap_tree_compact=%d (non-aligned dims)\n",
                    ok_idx ? 1 : 0, ok_tap ? 1 : 0);
        check(ok_idx && ok_tap, "qsa_tree_compact_idx_raw_layers & tap_tree_compact bitwise exact");

        cudaFree(d_pt); cudaFree(d0_k); cudaFree(d0_v); cudaFree(hm0_k); cudaFree(hm0_v);
        cudaFree(d1_k); cudaFree(d1_v); cudaFree(hm1_k); cudaFree(hm1_v);
        cudaFree(d1_ks); cudaFree(d1_vs); cudaFree(hm1_ks); cudaFree(hm1_vs);
        cudaFree(d2_k); cudaFree(d2_v); cudaFree(hm2_k); cudaFree(hm2_v);
        cudaFree(d3_k); cudaFree(d3_ks); cudaFree(d3_v);
        cudaFree(hm3_k); cudaFree(hm3_ks); cudaFree(hm3_v);
        cudaFree(d_idx); cudaFree(d_tap);
    }

    if (do_bench) {
        // 30-layer GDN T=8 TreeWY vs sequential gdn_step_norm_multi microbench
        uint32_t anc[8] = {};
        for (int u = 1; u < 8; ++u) anc[u] = anc[TOPOS[3][u]] | (1u << TOPOS[3][u]);
        cudaEvent_t eb, ee;
        ck(cudaEventCreate(&eb), "ev"); ck(cudaEventCreate(&ee), "ev");
        for (int bti : {0, 3}) {
            int32_t h_dfs_b[8] = {};
            strata::spec::pack_tree_dfs_ops(TOPOS[bti], 8, h_dfs_b);
            ck(cudaMemcpy(d_par, TOPOS[bti], 32, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_par + 8, h_dfs_b, 32, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_anc, anc, 32, cudaMemcpyHostToDevice), "cp");
            for (int i = 0; i < 10; ++i)
                gdn_tree_wy_norm(d_state, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y, HK, HV, 8, d_par, d_anc, st, d_xq, d_par + 8);
            ck(cudaStreamSynchronize(st), "sync");
            ck(cudaEventRecord(eb, st), "rec");
            for (int i = 0; i < 300; ++i)
                gdn_tree_wy_norm(d_state, d_h, C, d_gate, d_beta, d_z, d_gam, EPS, d_y, HK, HV, 8, d_par, d_anc, st, d_xq, d_par + 8);
            ck(cudaEventRecord(ee, st), "rec");
            ck(cudaEventSynchronize(ee), "sync");
            float ms_wy = 0.0f;
            ck(cudaEventElapsedTime(&ms_wy, eb, ee), "el");
            std::printf("BENCH 30L gdn_tree_wy_norm (T=8 %-6s prepacked, qfuse): %.3f ms\n", TOPO_NAMES[bti], ms_wy / 10.0f);
        }
        cudaEventDestroy(eb); cudaEventDestroy(ee);
    }

    cudaFree(d_state); cudaFree(d_qkv); cudaFree(d_w); cudaFree(d_h);
    cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_z); cudaFree(d_gam);
    cudaFree(d_y); cudaFree(d_y_lin); cudaFree(d_par); cudaFree(d_anc); cudaFree(d_tc); cudaFree(d_xq);
    cudaStreamDestroy(st);

#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
    // Test: calibrated multi-CTA Tree-16 selector (BF16 + Q4_0, rows=7 and 14, with/without log_z_tail)
    {
        std::printf("\n[calibrated df2_select_tree16_calibrated parity]\n");
        std::mt19937 crng(777123u);
        std::normal_distribution<float> cnd(0.0f, 0.8f);
        constexpr int RANK = 256;
        constexpr int VOC = 512;
        std::vector<float> h_pred_f((size_t) VOC * RANK), h_succ_f((size_t) VOC * RANK);
        std::vector<uint16_t> h_pred_bf((size_t) VOC * RANK), h_succ_bf((size_t) VOC * RANK);
        for (size_t i = 0; i < h_pred_f.size(); ++i) {
            h_pred_bf[i] = f32_to_bf16(cnd(crng));
            h_pred_f[i] = bf16_to_f32_h(h_pred_bf[i]);
            h_succ_bf[i] = f32_to_bf16(cnd(crng));
            h_succ_f[i] = bf16_to_f32_h(h_succ_bf[i]);
        }
        auto pack_q4 = [&](const std::vector<float>& src, std::vector<uint8_t>& dst, std::vector<float>& deq) {
            constexpr int BLKS = RANK / 32;
            dst.assign((size_t) VOC * BLKS * 18u, 0u);
            deq.assign(src.size(), 0.0f);
            for (int row = 0; row < VOC; ++row) {
                for (int b = 0; b < BLKS; ++b) {
                    const float* s = src.data() + (size_t) row * RANK + b * 32;
                    float am = 0.0f;
                    for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(s[j]));
                    const float df = am / 7.0f;
                    const __half dh = __float2half(df);
                    const float d = __half2float(dh);
                    uint16_t d16 = 0;
                    std::memcpy(&d16, &dh, 2);
                    uint8_t* o = dst.data() + ((size_t) row * BLKS + b) * 18u;
                    o[0] = (uint8_t) (d16 & 0xffu);
                    o[1] = (uint8_t) (d16 >> 8);
                    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int q0 = std::clamp((int) std::lrintf(s[j] * id) + 8, 0, 15);
                        const int q1 = std::clamp((int) std::lrintf(s[j + 16] * id) + 8, 0, 15);
                        o[2 + j] = (uint8_t) (q0 | (q1 << 4));
                        deq[(size_t) row * RANK + b * 32 + j] = (float) (q0 - 8) * d;
                        deq[(size_t) row * RANK + b * 32 + j + 16] = (float) (q1 - 8) * d;
                    }
                }
            }
        };
        std::vector<uint8_t> h_pred_q4, h_succ_q4;
        std::vector<float> h_pred_q4f, h_succ_q4f;
        pack_q4(h_pred_f, h_pred_q4, h_pred_q4f);
        pack_q4(h_succ_f, h_succ_q4, h_succ_q4f);

        uint16_t *d_pred_bf = nullptr, *d_succ_bf = nullptr;
        uint8_t *d_pred_q4 = nullptr, *d_succ_q4 = nullptr;
        ck(cudaMalloc(&d_pred_bf, h_pred_bf.size() * 2), "m");
        ck(cudaMalloc(&d_succ_bf, h_succ_bf.size() * 2), "m");
        ck(cudaMalloc(&d_pred_q4, h_pred_q4.size()), "m");
        ck(cudaMalloc(&d_succ_q4, h_succ_q4.size()), "m");
        ck(cudaMemcpy(d_pred_bf, h_pred_bf.data(), h_pred_bf.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_succ_bf, h_succ_bf.data(), h_succ_bf.size() * 2, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_pred_q4, h_pred_q4.data(), h_pred_q4.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_succ_q4, h_succ_q4.data(), h_succ_q4.size(), cudaMemcpyHostToDevice), "cp");

        float *d_hp = nullptr, *d_un = nullptr, *d_lzt = nullptr, *d_lat = nullptr, *d_reach = nullptr;
        int32_t *d_tok = nullptr, *d_anc_t = nullptr, *d_otok = nullptr, *d_opar = nullptr, *d_odep = nullptr;
        uint32_t* d_oanc = nullptr;
        ck(cudaMalloc(&d_hp, 14 * RANK * 4), "m");
        ck(cudaMalloc(&d_un, 14 * 16 * 4), "m");
        ck(cudaMalloc(&d_lzt, 14 * 4), "m");
        ck(cudaMalloc(&d_lat, 14 * 256 * 4), "m");
        ck(cudaMalloc(&d_tok, 14 * 16 * 4), "m");
        ck(cudaMalloc(&d_anc_t, 4), "m");
        ck(cudaMalloc(&d_otok, 16 * 4), "m");
        ck(cudaMalloc(&d_opar, 16 * 4), "m");
        ck(cudaMalloc(&d_odep, 16 * 4), "m");
        ck(cudaMalloc(&d_oanc, 16 * 4), "m");
        ck(cudaMalloc(&d_reach, 16 * 4), "m");

        const int32_t anchor_tok = 19;
        ck(cudaMemcpy(d_anc_t, &anchor_tok, 4, cudaMemcpyHostToDevice), "cp");

        for (int rows : {7, 14}) {
            std::vector<float> h_hp((size_t) rows * RANK);
            std::vector<float> h_un((size_t) rows * 16u);
            std::vector<float> h_lzt((size_t) rows);
            std::vector<int32_t> h_tok((size_t) rows * 16u);
            for (auto& x : h_hp) x = cnd(crng) * 0.5f;
            for (auto& x : h_un) x = cnd(crng) * 2.0f;
            for (int r = 0; r < rows; ++r) {
                h_lzt[r] = -1.5f + 0.2f * (float) r;
                for (int c = 0; c < 16; ++c) h_tok[r * 16 + c] = 1 + (r * 31 + c * 7) % (VOC - 1);
            }
            ck(cudaMemcpy(d_hp, h_hp.data(), h_hp.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_un, h_un.data(), h_un.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_lzt, h_lzt.data(), h_lzt.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice), "cp");

            for (int q4 = 0; q4 <= 1; ++q4) {
                for (int use_lzt = 0; use_lzt <= 1; ++use_lzt) {
                    const auto& pf = q4 ? h_pred_q4f : h_pred_f;
                    const auto& sf = q4 ? h_succ_q4f : h_succ_f;
                    const strata::spec::Df2Tree16CalParams cal{1.5f, 0.5f, 0.5f, 1.0f};
                    std::vector<float> sc0(16u), scp((size_t) (rows - 1) * 256u), r_alpha((size_t) rows, 1.0f);
                    for (int r = 0; r < rows; ++r) {
                        const float beta = (r == 0) ? cal.beta0 : cal.beta_deep;
                        if (r == 0) {
                            for (int c = 0; c < 16; ++c) {
                                float dot = 0.0f;
                                for (int k = 0; k < RANK; ++k) dot += pf[(size_t) anchor_tok * RANK + k] * h_hp[k] * sf[(size_t) h_tok[c] * RANK + k];
                                sc0[c] = h_un[c] + beta * dot;
                            }
                        } else {
                            for (int p = 0; p < 16; ++p) {
                                const int pt = h_tok[(r - 1) * 16 + p];
                                for (int c = 0; c < 16; ++c) {
                                    const int ct = h_tok[r * 16 + c];
                                    float dot = 0.0f;
                                    for (int k = 0; k < RANK; ++k) dot += pf[(size_t) pt * RANK + k] * h_hp[r * RANK + k] * sf[(size_t) ct * RANK + k];
                                    scp[((r - 1) * 16 + p) * 16 + c] = h_un[r * 16 + c] + beta * dot;
                                }
                            }
                        }
                        if (use_lzt) {
                            float umax = h_un[r * 16];
                            for (int j = 1; j < 16; ++j) umax = std::max(umax, h_un[r * 16 + j]);
                            const float um = std::max(umax, h_lzt[r]);
                            float zt = 0.0f;
                            for (int j = 0; j < 16; ++j) zt += std::exp(h_un[r * 16 + j] - um);
                            const float den = zt + std::exp(h_lzt[r] - um);
                            r_alpha[r] = (den > 0.0f) ? (zt / den) : 0.0f;
                        }
                    }
                    const strata::spec::TreePlan16 ref = strata::spec::select_tree16_calibrated_host(
                        rows, 16, anchor_tok, h_tok.data(), sc0.data(), scp.data(), cal, use_lzt ? r_alpha.data() : nullptr);

                    df2_select_tree16_calibrated(
                        d_hp, d_un, d_tok,
                        q4 ? reinterpret_cast<const uint16_t*>(d_pred_q4) : d_pred_bf,
                        q4 ? reinterpret_cast<const uint16_t*>(d_succ_q4) : d_succ_bf,
                        RANK, rows, 16, d_anc_t, cal.tau, cal.beta0, cal.beta_deep, cal.gamma,
                        d_lat, d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, q4 != 0, use_lzt ? d_lzt : nullptr);

                    int32_t g_tok[16], g_par[16], g_dep[16];
                    uint32_t g_anc[16];
                    float g_reach[16];
                    ck(cudaMemcpy(g_tok, d_otok, 64, cudaMemcpyDeviceToHost), "d2h");
                    ck(cudaMemcpy(g_par, d_opar, 64, cudaMemcpyDeviceToHost), "d2h");
                    ck(cudaMemcpy(g_dep, d_odep, 64, cudaMemcpyDeviceToHost), "d2h");
                    ck(cudaMemcpy(g_anc, d_oanc, 64, cudaMemcpyDeviceToHost), "d2h");
                    ck(cudaMemcpy(g_reach, d_reach, 64, cudaMemcpyDeviceToHost), "d2h");
                    bool eq = true;
                    float max_err = 0.0f;
                    for (int u = 0; u < 16; ++u) {
                        if (g_tok[u] != ref.tok[u] || g_par[u] != ref.parent[u] ||
                            g_dep[u] != ref.depth[u] || g_anc[u] != ref.anc_mask[u]) eq = false;
                        max_err = std::max(max_err, std::fabs(g_reach[u] - ref.reach[u]));
                    }
                    std::printf("  cal_tree16 rows=%2d %s lzt=%d: eq=%d max_reach_err=%.3e\n",
                                rows, q4 ? "Q4_0" : "BF16", use_lzt, eq ? 1 : 0, max_err);
                    check(eq && max_err < 1e-5f, "df2_select_tree16_calibrated matches host reference");
                }
            }
        }

        if (do_bench) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            constexpr int IT = 200;
            for (int w = 0; w < 20; ++w) {
                df2_select_tree16(d_hp, d_un, d_tok, d_pred_bf, d_succ_bf, RANK, 7, 16, d_anc_t,
                                  d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, false, nullptr);
            }
            ck(cudaDeviceSynchronize(), "sync");
            ck(cudaEventRecord(e0), "ev");
            for (int w = 0; w < IT; ++w) {
                df2_select_tree16(d_hp, d_un, d_tok, d_pred_bf, d_succ_bf, RANK, 7, 16, d_anc_t,
                                  d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, false, nullptr);
            }
            ck(cudaEventRecord(e1), "ev"); ck(cudaEventSynchronize(e1), "sync");
            float ms_legacy = 0.0f; ck(cudaEventElapsedTime(&ms_legacy, e0, e1), "el");
            for (int w = 0; w < 20; ++w) {
                df2_select_tree16_calibrated(d_hp, d_un, d_tok, d_pred_bf, d_succ_bf, RANK, 7, 16, d_anc_t,
                                             1.5f, 0.5f, 0.5f, 1.0f, d_lat,
                                             d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, false, nullptr);
            }
            ck(cudaDeviceSynchronize(), "sync");
            ck(cudaEventRecord(e0), "ev");
            for (int w = 0; w < IT; ++w) {
                df2_select_tree16_calibrated(d_hp, d_un, d_tok, d_pred_bf, d_succ_bf, RANK, 7, 16, d_anc_t,
                                             1.5f, 0.5f, 0.5f, 1.0f, d_lat,
                                             d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, false, nullptr);
            }
            ck(cudaEventRecord(e1), "ev"); ck(cudaEventSynchronize(e1), "sync");
            float ms_cal = 0.0f; ck(cudaEventElapsedTime(&ms_cal, e0, e1), "el");
            for (int w = 0; w < 20; ++w) {
                df2_select_tree16_calibrated(d_hp, d_un, d_tok, reinterpret_cast<const uint16_t*>(d_pred_q4),
                                             reinterpret_cast<const uint16_t*>(d_succ_q4), RANK, 7, 16, d_anc_t,
                                             1.5f, 0.5f, 0.5f, 1.0f, d_lat,
                                             d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, true, nullptr);
            }
            ck(cudaDeviceSynchronize(), "sync");
            ck(cudaEventRecord(e0), "ev");
            for (int w = 0; w < IT; ++w) {
                df2_select_tree16_calibrated(d_hp, d_un, d_tok, reinterpret_cast<const uint16_t*>(d_pred_q4),
                                             reinterpret_cast<const uint16_t*>(d_succ_q4), RANK, 7, 16, d_anc_t,
                                             1.5f, 0.5f, 0.5f, 1.0f, d_lat,
                                             d_otok, d_opar, d_odep, d_oanc, d_reach, nullptr, true, nullptr);
            }
            ck(cudaEventRecord(e1), "ev"); ck(cudaEventSynchronize(e1), "sync");
            float ms_cal_q4 = 0.0f; ck(cudaEventElapsedTime(&ms_cal_q4, e0, e1), "el");
            std::printf("  bench (rows=7, T=16): legacy=%.1f us | cal_BF16=%.1f us | cal_Q4=%.1f us\n",
                        ms_legacy * 1000.0f / IT, ms_cal * 1000.0f / IT, ms_cal_q4 * 1000.0f / IT);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        cudaFree(d_pred_bf); cudaFree(d_succ_bf); cudaFree(d_pred_q4); cudaFree(d_succ_q4);
        cudaFree(d_hp); cudaFree(d_un); cudaFree(d_lzt); cudaFree(d_lat); cudaFree(d_tok);
        cudaFree(d_anc_t); cudaFree(d_otok); cudaFree(d_opar); cudaFree(d_odep); cudaFree(d_oanc); cudaFree(d_reach);
    }
#endif  // STRATA_Q4_LITE && STRATA_RTX30_CUDA

    // Test: depth-keyed GPU exp-race tree verification parity vs sequential T=1 sample_tokens
    {
        std::printf("\n[depth-keyed GPU exp-race tree sampling parity]\n");
        std::mt19937 srng(424242u);
        std::normal_distribution<float> snd(0.0f, 3.0f);
        constexpr int NV = 4096;
        constexpr int T = 16;
        constexpr int H = 64;
        constexpr uint64_t POS0 = 1000ull;

        strata::spec::TreePlan16 tp{};
        tp.T = T;
        const int32_t pars[T] = {-1, 0, 0, 1, 1, 2, 3, 5, 5, 6, 7, 8, 9, 10, 11, 12};
        for (int u = 0; u < T; ++u) {
            tp.tok[u] = 10 + u * 3;
            tp.parent[u] = pars[u];
            tp.depth[u] = (u == 0) ? 0 : (tp.depth[pars[u]] + 1);
        }
        std::vector<int32_t> tail(32);
        for (int i = 0; i < 32; ++i) tail[i] = 10 + (i % 12) * 3;
        std::vector<int32_t> h_hist((size_t) T * H);
        strata::spec::tree_penalty_rows(tail.data(), (int64_t) tail.size(), tp, T, H, h_hist.data());

        std::vector<float> h_logits((size_t) T * NV);
        for (auto& x : h_logits) x = snd(srng);

        float* d_logits = nullptr;
        int *d_hist = nullptr, *d_out_tree = nullptr, *d_out_seq = nullptr;
        ck(cudaMalloc(&d_logits, h_logits.size() * 4), "m");
        ck(cudaMalloc(&d_hist, h_hist.size() * 4), "m");
        ck(cudaMalloc(&d_out_tree, T * 4), "m");
        ck(cudaMalloc(&d_out_seq, T * 4), "m");
        ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice), "cp");

        for (int pen_on = 0; pen_on <= 1; ++pen_on) {
            strata::kernels::SamplerParams sp{};
            sp.temperature = 0.7f;
            sp.top_k = 40;
            sp.top_p = 0.9f;
            sp.min_p = 0.05f;
            sp.seed = 42ull;
            sp.gumbel = true;
            sp.penalty_last_n = pen_on ? H : 0;
            sp.penalty_repeat = pen_on ? 1.1f : 1.0f;

            strata::kernels::SamplerSlotRow rows[T];
            for (int u = 0; u < T; ++u) {
                rows[u].params = sp;
                rows[u].params.counter = POS0 + (uint64_t) tp.depth[u];
                rows[u].history = pen_on ? (d_hist + (size_t) u * H) : nullptr;
                rows[u].history_len = pen_on ? H : 0;
                rows[u].logits_row = u;
                rows[u].out_idx = u;
            }
            const bool ok_slots = strata::kernels::sample_tokens_slots(d_logits, NV, rows, T, d_out_tree, nullptr);
            check(ok_slots, "exp_race_tree: sample_tokens_slots succeeded");
            for (int u = 0; u < T; ++u) {
                strata::kernels::SamplerParams sp_u = sp;
                sp_u.counter = POS0 + (uint64_t) tp.depth[u];
                strata::kernels::sample_tokens(d_logits + (size_t) u * NV, 1, NV,
                                               pen_on ? (d_hist + (size_t) u * H) : nullptr,
                                               pen_on ? H : 0, sp_u, d_out_seq + u, nullptr);
            }
            int g_tree[T] = {}, g_seq[T] = {};
            ck(cudaMemcpy(g_tree, d_out_tree, sizeof(g_tree), cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(g_seq, d_out_seq, sizeof(g_seq), cudaMemcpyDeviceToHost), "d2h");
            int diff = 0;
            for (int u = 0; u < T; ++u) if (g_tree[u] != g_seq[u]) ++diff;
            std::printf("  exp_race_tree pen=%d: diff=%d/%d\n", pen_on, diff, T);
            check(diff == 0, "exp_race_tree: bit-exact match vs sequential T=1 sample_tokens");
        }
        cudaFree(d_logits); cudaFree(d_hist); cudaFree(d_out_tree); cudaFree(d_out_seq);
    }

    if (g_fail == 0) std::printf("tree_verify_parity: PASS\n");
    return g_fail ? 1 : 0;
}
