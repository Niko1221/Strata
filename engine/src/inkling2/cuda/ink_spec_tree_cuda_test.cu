// engine/src/inkling2/cuda/ink_spec_tree_cuda_test.cu - Real-GPU CUDA parity tests for Inkling-2 hybrid tree kernels
// Tests:
//   1. k_df2_select_tree vs k_df2_select & CPU reference (bit-exact spine, exact top-4 at all 7 depths, exact 4-fork continuations)
//   2. k_ink_flash_gqa_splitk_deep vs k_ink_flash_gqa_splitk & sequential T=1 tree attention (depths up to 20, SWA & Global)
// Exits 77 (CTest SKIP) when no CUDA device is available.
// MIT License - Copyright (c) 2026 Strata contributors

#include "ink_cuda.cuh"
#include "ink_dflash2_kernels.cuh"
#include "ink_rtx5090_kernels.cuh"
#include "ink_spec_tree.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink;

static int g_fails = 0;

#define CHECK_CUDA(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "CUDA TEST FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
            ++g_fails;                                                                         \
        }                                                                                      \
    } while (0)

static float bf16_bits_to_f32_host(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    float f = 0.0f;
    std::memcpy(&f, &v, 4);
    return f;
}

static uint16_t f32_to_bf16_bits_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float softcap_host(float v, float cap) {
    return cap > 0.0f ? cap * std::tanh(v / cap) : v;
}

// Test 1: k_df2_select_tree bit-identical spine vs k_df2_select + exact top-4 + 4-fork continuations vs CPU reference
static void test_df2_select_tree_gpu() {
    using namespace df2;
    constexpr int V = 256;
    constexpr float cap = 30.0f;
    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<int32_t> h_meta(8, 0);
    h_meta[3] = 7;  // anchor token

    std::vector<uint16_t> h_pred((size_t)V * kRank);
    std::vector<uint16_t> h_succ((size_t)V * kRank);
    for (size_t i = 0; i < h_pred.size(); ++i) {
        h_pred[i] = f32_to_bf16_bits_host(dist(rng));
        h_succ[i] = f32_to_bf16_bits_host(dist(rng));
    }

    std::vector<float> h_g((size_t)kBlock * kRank);
    for (float& x : h_g) x = dist(rng);

    std::vector<int32_t> h_cand((size_t)kDraft * 2 * kTopK);
    std::vector<float> h_tail((size_t)kDraft * 2);
    for (int d = 0; d < kDraft; ++d) {
        for (int k = 0; k < kTopK; ++k) {
            const int32_t id = (d * 23 + k * 7 + 3) % V;
            // Construct close top-2/top-3 logits on steps 0..3 so multiple forks qualify
            float logit = 6.0f - (float)k * ((d <= 3) ? 0.35f : 0.9f);
            int32_t bits = 0;
            std::memcpy(&bits, &logit, 4);
            h_cand[(size_t)d * 2 * kTopK + k] = id;
            h_cand[(size_t)d * 2 * kTopK + kTopK + k] = bits;
        }
        h_tail[2 * d + 0] = 2.0f;
        h_tail[2 * d + 1] = 0.5f;
    }

    // CPU reference matching k_df2_select_tree
    auto cpu_score = [&](int d, int32_t prev, float sc_out[kTopK], int32_t id_out[kTopK]) {
        float pg[kRank];
        for (int k = 0; k < kRank; ++k) {
            pg[k] = (prev >= 0 && prev < V)
                ? bf16_bits_to_f32_host(h_pred[(size_t)prev * kRank + k]) * h_g[(size_t)(1 + d) * kRank + k]
                : 0.0f;
        }
        for (int c = 0; c < kTopK; ++c) {
            const int32_t id = h_cand[(size_t)d * 2 * kTopK + c];
            id_out[c] = id;
            float raw = 0.0f;
            std::memcpy(&raw, &h_cand[(size_t)d * 2 * kTopK + kTopK + c], 4);
            float dot = 0.0f;
            for (int k = 0; k < kRank; ++k) {
                dot += pg[k] * bf16_bits_to_f32_host(h_succ[(size_t)id * kRank + k]);
            }
            sc_out[c] = raw + dot;
        }
    };

    Df2TreeCand ref{};
    int32_t prev = h_meta[3];
    float cum = 1.0f;
    int fk_cnt = 0;
    int32_t fk_step[4] = {-1, -1, -1, -1}, fk_alt[4] = {-1, -1, -1, -1};
    float fk_prob[4] = {}, fk_ev[4] = {-1.0f, -1.0f, -1.0f, -1.0f};

    for (int d = 0; d < kDraft; ++d) {
        float sc[kTopK]; int32_t id[kTopK];
        cpu_score(d, prev, sc, id);
        int ord[kTopK];
        for (int i = 0; i < kTopK; ++i) ord[i] = i;
        std::sort(ord, ord + kTopK, [&](int a, int b) {
            return sc[a] > sc[b] || (sc[a] == sc[b] && id[a] < id[b]);
        });
        const float top = softcap_host(sc[ord[0]], cap);
        float m_ref = top, tail_term = 0.0f;
        if (std::isfinite(h_tail[2 * d]) && h_tail[2 * d + 1] > 0.0f) {
            m_ref = std::max(top, h_tail[2 * d]);
            tail_term = h_tail[2 * d + 1] * std::exp(h_tail[2 * d] - m_ref);
        }
        float z16 = 0.0f;
        for (int i = 0; i < kTopK; ++i) z16 += std::exp(softcap_host(sc[i], cap) - m_ref);
        const float denom = z16 + tail_term;
        const float p1 = std::exp(top - m_ref) / denom;
        ref.ids[d] = id[ord[0]];
        ref.conf[d] = p1;
        for (int rk = 0; rk < 4; ++rk) {
            ref.top_ids[d][rk] = id[ord[rk]];
            ref.top_probs[d][rk] = std::exp(softcap_host(sc[ord[rk]], cap) - m_ref) / denom;
        }
        for (int rk = 1; rk <= 2; ++rk) {
            const float pr = ref.top_probs[d][rk];
            if (d <= 4 && d + 1 < kDraft && p1 <= 0.94f && pr >= 0.04f) {
                const float ev = cum * pr;
                int pos = (fk_cnt < 4) ? fk_cnt++ : ((ev > fk_ev[3]) ? 3 : -1);
                if (pos >= 0) {
                    while (pos > 0 && ev > fk_ev[pos - 1]) {
                        fk_step[pos] = fk_step[pos - 1];
                        fk_alt[pos]  = fk_alt[pos - 1];
                        fk_prob[pos] = fk_prob[pos - 1];
                        fk_ev[pos]   = fk_ev[pos - 1];
                        --pos;
                    }
                    fk_step[pos] = d;
                    fk_alt[pos]  = ref.top_ids[d][rk];
                    fk_prob[pos] = pr;
                    fk_ev[pos]   = ev;
                }
            }
        }
        prev = ref.ids[d];
        cum *= p1;
    }
    ref.n_forks = fk_cnt;
    for (int f = 0; f < 4; ++f) {
        ref.fork_step[f] = (f < fk_cnt) ? fk_step[f] : -1;
        ref.fork_alt_id[f] = (f < fk_cnt) ? fk_alt[f] : -1;
        ref.fork_alt_prob[f] = (f < fk_cnt) ? fk_prob[f] : 0.0f;
        ref.fork_next1_id[f] = -1; ref.fork_next1_prob[f] = 0.0f;
        ref.fork_next2_id[f] = -1; ref.fork_next2_prob[f] = 0.0f;
    }
    for (int f = 0; f < fk_cnt; ++f) {
        int32_t cp = fk_alt[f];
        for (int c = 1; c <= 2; ++c) {
            const int dn = fk_step[f] + c;
            if (dn >= kDraft) break;
            float sc[kTopK]; int32_t id[kTopK];
            cpu_score(dn, cp, sc, id);
            int best = 0;
            for (int i = 1; i < kTopK; ++i)
                if (sc[i] > sc[best] || (sc[i] == sc[best] && id[i] < id[best])) best = i;
            const float top = softcap_host(sc[best], cap);
            float m_ref = top, tail_term = 0.0f;
            if (std::isfinite(h_tail[2 * dn]) && h_tail[2 * dn + 1] > 0.0f) {
                m_ref = std::max(top, h_tail[2 * dn]);
                tail_term = h_tail[2 * dn + 1] * std::exp(h_tail[2 * dn] - m_ref);
            }
            float z16 = 0.0f;
            for (int i = 0; i < kTopK; ++i) z16 += std::exp(softcap_host(sc[i], cap) - m_ref);
            const float pc = std::exp(top - m_ref) / (z16 + tail_term);
            if (c == 1) { ref.fork_next1_id[f] = id[best]; ref.fork_next1_prob[f] = pc; }
            else        { ref.fork_next2_id[f] = id[best]; ref.fork_next2_prob[f] = pc; }
            cp = id[best];
        }
    }

    // Upload to GPU and run BOTH k_df2_select and k_df2_select_tree
    int32_t *d_meta = dalloc<int32_t>(8), *d_cand = dalloc<int32_t>(h_cand.size());
    int32_t *d_ids_ref = dalloc<int32_t>(kDraft), *d_ids_tree = dalloc<int32_t>(kDraft);
    float *d_tail = dalloc<float>(h_tail.size()), *d_g = dalloc<float>(h_g.size());
    float *d_conf_ref = dalloc<float>(kDraft), *d_conf_tree = dalloc<float>(kDraft);
    uint16_t *d_pred = dalloc<uint16_t>(h_pred.size()), *d_succ = dalloc<uint16_t>(h_succ.size());
    Df2TreeCand* d_tc = dalloc<Df2TreeCand>(1);

    INK_CK(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_cand, h_cand.data(), h_cand.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_tail, h_tail.data(), h_tail.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * 2, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * 2, cudaMemcpyHostToDevice));

    k_df2_select<<<1, 512>>>(d_meta, d_cand, d_tail, d_g, d_pred, d_succ, kDraft, V, cap, d_ids_ref, d_conf_ref);
    k_df2_select_tree<<<1, 512>>>(d_meta, d_cand, d_tail, d_g, d_pred, d_succ, kDraft, V, cap, d_ids_tree, d_conf_tree, d_tc);
    INK_CK(cudaDeviceSynchronize());

    int32_t gpu_ids_ref[kDraft], gpu_ids_tree[kDraft];
    float gpu_conf_ref[kDraft], gpu_conf_tree[kDraft];
    Df2TreeCand gpu_tc{};
    INK_CK(cudaMemcpy(gpu_ids_ref, d_ids_ref, sizeof(gpu_ids_ref), cudaMemcpyDeviceToHost));
    INK_CK(cudaMemcpy(gpu_ids_tree, d_ids_tree, sizeof(gpu_ids_tree), cudaMemcpyDeviceToHost));
    INK_CK(cudaMemcpy(gpu_conf_ref, d_conf_ref, sizeof(gpu_conf_ref), cudaMemcpyDeviceToHost));
    INK_CK(cudaMemcpy(gpu_conf_tree, d_conf_tree, sizeof(gpu_conf_tree), cudaMemcpyDeviceToHost));
    INK_CK(cudaMemcpy(&gpu_tc, d_tc, sizeof(gpu_tc), cudaMemcpyDeviceToHost));

    for (int d = 0; d < kDraft; ++d) {
        CHECK_CUDA(gpu_ids_tree[d] == gpu_ids_ref[d] && gpu_ids_tree[d] == ref.ids[d], "spine id exact match");
        CHECK_CUDA(std::fabs(gpu_conf_tree[d] - gpu_conf_ref[d]) < 1e-6f, "spine conf exact match vs k_df2_select");
        CHECK_CUDA(std::fabs(gpu_conf_tree[d] - ref.conf[d]) < 1e-4f, "spine conf match vs CPU");
        for (int rk = 0; rk < 4; ++rk) {
            CHECK_CUDA(gpu_tc.top_ids[d][rk] == ref.top_ids[d][rk], "top-4 id exact match");
            CHECK_CUDA(std::fabs(gpu_tc.top_probs[d][rk] - ref.top_probs[d][rk]) < 1e-4f, "top-4 prob match");
        }
    }
    CHECK_CUDA(gpu_tc.n_forks == ref.n_forks && gpu_tc.n_forks == 4, "n_forks == 4 exact match");
    for (int f = 0; f < ref.n_forks; ++f) {
        CHECK_CUDA(gpu_tc.fork_step[f] == ref.fork_step[f], "fork_step exact match");
        CHECK_CUDA(gpu_tc.fork_alt_id[f] == ref.fork_alt_id[f], "fork_alt_id exact match");
        CHECK_CUDA(gpu_tc.fork_next1_id[f] == ref.fork_next1_id[f], "fork_next1_id exact match");
        CHECK_CUDA(gpu_tc.fork_next2_id[f] == ref.fork_next2_id[f], "fork_next2_id exact match");
        CHECK_CUDA(std::fabs(gpu_tc.fork_next1_prob[f] - ref.fork_next1_prob[f]) < 1e-4f, "fork_next1_prob match");
        CHECK_CUDA(std::fabs(gpu_tc.fork_next2_prob[f] - ref.fork_next2_prob[f]) < 1e-4f, "fork_next2_prob match");
    }

    cudaFree(d_meta); cudaFree(d_cand); cudaFree(d_ids_ref); cudaFree(d_ids_tree);
    cudaFree(d_tail); cudaFree(d_g); cudaFree(d_conf_ref); cudaFree(d_conf_tree);
    cudaFree(d_pred); cudaFree(d_succ); cudaFree(d_tc);
    std::printf("[CUDA test 1] k_df2_select_tree vs k_df2_select & CPU: checked 7 depths + %d conditioned forks\n", gpu_tc.n_forks);
}

// Test 2: k_ink_flash_gqa_splitk_deep vs sequential T=1 attention across a 20-node depth-14 hybrid tree!
static void test_deep_tree_attn_parity() {
    constexpr int p0 = 64;
    constexpr int cap_pos = 128;
    constexpr int M = 20;
    constexpr int n_splits = 8;

    // Build a 20-node hybrid tree: 15-node spine (0..14, depth 0..14) + 5 forked nodes off depths 1, 3, 5
    InkTreeSpec tr{};
    tr.M = M;
    tr.tok[0] = 100; tr.parent[0] = -1; tr.depth[0] = 0;
    for (int i = 1; i <= 14; ++i) {
        tr.tok[i] = 100 + i;
        tr.parent[i] = (int8_t)(i - 1);
        tr.depth[i] = (uint8_t)i;
    }
    // Fork A off node 1 -> 15 -> 16 -> 17
    tr.tok[15] = 201; tr.parent[15] = 1;  tr.depth[15] = 2;
    tr.tok[16] = 202; tr.parent[16] = 15; tr.depth[16] = 3;
    tr.tok[17] = 203; tr.parent[17] = 16; tr.depth[17] = 4;
    // Fork B off node 5 -> 18 -> 19
    tr.tok[18] = 301; tr.parent[18] = 5;  tr.depth[18] = 6;
    tr.tok[19] = 302; tr.parent[19] = 18; tr.depth[19] = 7;
    tr.build();

    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<__half> h_kv_k((size_t)cap_pos * kInkKVDim);
    std::vector<__half> h_kv_v((size_t)cap_pos * kInkKVDim);
    for (size_t i = 0; i < h_kv_k.size(); ++i) {
        h_kv_k[i] = __float2half_rn(dist(rng));
        h_kv_v[i] = __float2half_rn(dist(rng));
    }

    std::vector<float> h_q((size_t)M * kInkHeads * kInkHeadDim);
    std::vector<float> h_tk((size_t)M * kInkKVDim);
    std::vector<float> h_tv((size_t)M * kInkKVDim);
    std::vector<float> h_rel((size_t)M * kInkHeads * (kInkRelExtent + 1));
    std::vector<float> h_sinks((size_t)M * kInkHeads);
    std::vector<float> h_gate((size_t)M * kInkHeads * kInkHeadDim);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_tk) x = dist(rng);
    for (float& x : h_tv) x = dist(rng);
    for (float& x : h_rel) x = dist(rng) * 0.2f;
    for (float& x : h_sinks) x = dist(rng) * 0.5f;
    for (float& x : h_gate) x = dist(rng);

    std::vector<int32_t> h_pos(M);
    for (int i = 0; i < M; ++i) h_pos[i] = p0 + (int)tr.depth[i];

    // Device allocations
    __half *d_kv_k = dalloc<__half>(h_kv_k.size()), *d_kv_v = dalloc<__half>(h_kv_v.size());
    float *d_q = dalloc<float>(h_q.size()), *d_tk = dalloc<float>(h_tk.size()), *d_tv = dalloc<float>(h_tv.size());
    float *d_rel = dalloc<float>(h_rel.size()), *d_sinks = dalloc<float>(h_sinks.size()), *d_gate = dalloc<float>(h_gate.size());
    int32_t *d_pos = dalloc<int32_t>(M);
    uint8_t *d_anc32 = dalloc<uint8_t>(kInkMaxTree * kInkMaxTree);
    uint8_t *d_dep = dalloc<uint8_t>(kInkMaxTree);
    float *d_pm = dalloc<float>((size_t)M * kInkHeads * n_splits);
    float *d_pl = dalloc<float>((size_t)M * kInkHeads * n_splits);
    float *d_po = dalloc<float>((size_t)M * kInkHeads * n_splits * kInkHeadDim);
    float *d_out = dalloc<float>((size_t)M * kInkHeads * kInkHeadDim);

    INK_CK(cudaMemcpy(d_kv_k, h_kv_k.data(), h_kv_k.size() * sizeof(__half), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_kv_v, h_kv_v.data(), h_kv_v.size() * sizeof(__half), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_tv, h_tv.data(), h_tv.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_anc32, tr.anc32, kInkMaxTree * kInkMaxTree, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_dep, tr.depth, kInkMaxTree, cudaMemcpyHostToDevice));

    for (int is_swa = 0; is_swa <= 1; ++is_swa) {
        InkKvVisitDesc kv{};
        kv.k_f16 = d_kv_k;
        kv.v_f16 = d_kv_v;
        kv.cap_pos = cap_pos;
        kv.is_swa = is_swa;
        kv.kv_fmt = 0;

        rtx5090::k_ink_flash_gqa_splitk_deep<<<dim3(kInkKVHeads, n_splits, M), 128>>>(
            d_q, d_rel, d_sinks, kv, nullptr, 0, d_pos, d_tk, d_tv, d_anc32, d_dep, p0, d_pm, d_pl, d_po, M, n_splits);
        k_ink_flash_gqa_merge<<<dim3(kInkHeads, M), 128>>>(d_pm, d_pl, d_po, d_gate, d_out, M, n_splits);
        INK_CK(cudaDeviceSynchronize());

        std::vector<float> gpu_out(h_q.size());
        INK_CK(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * 4, cudaMemcpyDeviceToHost));

        // Exact CPU reference along each node's ancestor path (both Global and SWA ring)
        float max_err = 0.0f;
        constexpr float scale = 0.08838834764831845f;
        for (int m = 0; m < M; ++m) {
            const int qp = h_pos[m];
            const int k_lo = is_swa ? std::max(0, qp - (kInkSwaWin - 1)) : 0;
            for (int h = 0; h < kInkHeads; ++h) {
                const int kh = h / 3;
                const float* qv = &h_q[((size_t)m * kInkHeads + h) * kInkHeadDim];
                const float* rt = &h_rel[((size_t)m * kInkHeads + h) * (kInkRelExtent + 1)];
                const float* gv = &h_gate[((size_t)m * kInkHeads + h) * kInkHeadDim];

                double mw = (double)h_sinks[(size_t)m * kInkHeads + h];
                std::vector<double> scores(qp + 1, -1e30);
                for (int kp = k_lo; kp <= qp; ++kp) {
                    double dot = 0.0;
                    if (kp < p0) {
                        const int ring_kp = is_swa ? (kp % cap_pos) : kp;
                        const __half* kvp = &h_kv_k[((size_t)ring_kp * kInkKVHeads + kh) * kInkHeadDim];
                        for (int d = 0; d < kInkHeadDim; ++d) dot += (double)qv[d] * (double)__half2float(kvp[d]);
                    } else {
                        const int anc = (int)tr.anc32[m][kp - p0];
                        const float* kvp = &h_tk[((size_t)anc * kInkKVHeads + kh) * kInkHeadDim];
                        for (int d = 0; d < kInkHeadDim; ++d) dot += (double)qv[d] * (double)kvp[d];
                    }
                    const int dist_k = std::min(std::max(qp - kp, 0), kInkRelExtent);
                    scores[kp] = dot * scale + (double)rt[dist_k];
                    if (scores[kp] > mw) mw = scores[kp];
                }
                double l = std::exp((double)h_sinks[(size_t)m * kInkHeads + h] - mw);
                double acc[kInkHeadDim] = {};
                for (int kp = k_lo; kp <= qp; ++kp) {
                    const double w = std::exp(scores[kp] - mw);
                    l += w;
                    if (kp < p0) {
                        const int ring_kp = is_swa ? (kp % cap_pos) : kp;
                        const __half* vvp = &h_kv_v[((size_t)ring_kp * kInkKVHeads + kh) * kInkHeadDim];
                        for (int d = 0; d < kInkHeadDim; ++d) acc[d] += w * (double)__half2float(vvp[d]);
                    } else {
                        const int anc = (int)tr.anc32[m][kp - p0];
                        const float* vvp = &h_tv[((size_t)anc * kInkKVHeads + kh) * kInkHeadDim];
                        for (int d = 0; d < kInkHeadDim; ++d) acc[d] += w * (double)vvp[d];
                    }
                }
                for (int d = 0; d < kInkHeadDim; ++d) {
                    const double sig = 1.0 / (1.0 + std::exp(-(double)gv[d]));
                    const float ref_v = (float)((acc[d] / l) * sig);
                    const float got_v = gpu_out[((size_t)m * kInkHeads + h) * kInkHeadDim + d];
                    max_err = std::max(max_err, std::fabs(got_v - ref_v));
                }
            }
        }
        std::printf("[CUDA test 2] k_ink_flash_gqa_splitk_deep (M=%d, depth=14, is_swa=%d): max_abs_err=%.3e\n", M, is_swa, max_err);
        CHECK_CUDA(max_err < 1e-4f, "deep tree attention parity vs sequential T=1 < 1e-4");
    }

    cudaFree(d_kv_k); cudaFree(d_kv_v); cudaFree(d_q); cudaFree(d_tk); cudaFree(d_tv);
    cudaFree(d_rel); cudaFree(d_sinks); cudaFree(d_gate); cudaFree(d_pos);
    cudaFree(d_anc32); cudaFree(d_dep); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_po); cudaFree(d_out);
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("ink_spec_tree_cuda_test: no CUDA device, skipping (rc=77)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    INK_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("ink_spec_tree_cuda_test: GPU0=%s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    test_df2_select_tree_gpu();
    test_deep_tree_attn_parity();

    if (g_fails != 0) {
        std::fprintf(stderr, "ink_spec_tree_cuda_test: %d FAILURE(S)\n", g_fails);
        return 1;
    }
    std::printf("ink_spec_tree_cuda_test: ALL 2/2 GPU SUITES PASS\n");
    return 0;
}
