// src/kernels/batch_rows_parity.cpp - the batch window's one-launch-for-all-rows kernels (#2234, STRATA_BATCH_ATTN_ROWS /
// STRATA_BATCH_GDN_GROUPS) against the per-row launches they replace, bitwise (GPU, synthetic, no model).
//
//   1. qsa_block_scores_rows   == qsa_block_scores, one call per row, each row with its OWN indexer keys;
//   2. qsa_decode_attn_batch_rows == qsa_decode_attn_batch, one call per row, each row over its OWN K/V pools
//      (int8 codes + scales, and fp16);
//   3. gdn_step_norm_groups    == gdn_step_norm_multi, one call per slot group, in the window (all outputs, the state
//      untouched) and in the 1-row commit (the state written after `keep` tokens), 1..16 groups (kGdnGroupsMax);
//   4. gdn_conv_l2_groups      == gdn_conv_l2_multi, one call per slot run (window and 1-row commit), 1..16 groups;
//   5. kv_append_q8_groups     == kv_append_q8_step(s), one call per slot run (own pools, page table, host copy);
//   6. native_qsa_indexer_append_slots == native_qsa_indexer_append(_steps), one call per slot run (own indexer state).
// Every case compares with memcmp, not a tolerance. Usage: batch_rows_parity
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

int bad = 0;
void report(const char* what, bool same) {
    std::printf("  %-64s %s\n", what, same ? "bitwise" : "*** DIFFERS ***");
    if (!same) ++bad;
}

// ---- 1. the block scores ----
void scores_case(int rows) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = 3000;
    std::mt19937 rng(11 + rows);
    std::normal_distribution<float> nd(0.f, 1.f);
    k::QsaScoreRows sr;
    sr.n = rows;
    std::vector<const float*> pooled(rows), dead(rows);
    std::vector<float> q((size_t) rows * s.idx_n_head * s.idx_dim);
    for (auto& x : q) x = nd(rng);
    std::vector<int32_t> steps((size_t) rows * k::kStepCount);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> p((size_t) max_blocks * s.idx_dim), d((size_t) s.idx_dim);
        for (auto& x : p) x = nd(rng);
        for (auto& x : d) x = nd(rng);
        pooled[r] = up(p);
        dead[r] = up(d);
        sr.pooled[r] = pooled[r];
        sr.dead[r] = dead[r];
        const int64_t pos = 700 + 997 * r + (r % 3) * 5;   // different lengths, and an incomplete block at the tail
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) pos;
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) (pos + 1);
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    const float* d_q = up(q);
    const int32_t* d_steps = up(steps);
    float *d_rows = nullptr, *d_ref = nullptr;
    const size_t n = (size_t) rows * max_blocks;
    ck(cudaMalloc(&d_rows, n * 4), "malloc");
    ck(cudaMalloc(&d_ref, n * 4), "malloc");
    ck(cudaMemset(d_rows, 0, n * 4), "memset");
    ck(cudaMemset(d_ref, 0, n * 4), "memset");
    k::qsa_block_scores_rows(sr, d_q, d_steps, rows, max_blocks, s, d_rows, nullptr);
    for (int r = 0; r < rows; ++r)
        k::qsa_block_scores(pooled[r], dead[r], d_q + (size_t) r * s.idx_n_head * s.idx_dim, d_steps + (size_t) r * k::kStepCount, 1,
                            max_blocks, s, d_ref + (size_t) r * max_blocks, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> a = down(d_rows, n), b = down(d_ref, n);
    char name[96];
    std::snprintf(name, sizeof name, "qsa_block_scores_rows, %d rows (own keys each)", rows);
    report(name, std::memcmp(a.data(), b.data(), n * 4) == 0);
    // the window selects with one top-k launch over all rows (row-independent) where the per-row path ran one per row
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    int32_t *i_rows = nullptr, *i_ref = nullptr;
    ck(cudaMalloc(&i_rows, (size_t) rows * cap * 4), "malloc");
    ck(cudaMalloc(&i_ref, (size_t) rows * cap * 4), "malloc");
    ck(cudaMemset(i_rows, 0, (size_t) rows * cap * 4), "memset");
    ck(cudaMemset(i_ref, 0, (size_t) rows * cap * 4), "memset");
    k::qsa_block_topk(d_ref, d_steps, rows, max_blocks, cap, s, i_rows, nullptr);
    for (int r = 0; r < rows; ++r)
        k::qsa_block_topk(d_ref + (size_t) r * max_blocks, d_steps + (size_t) r * k::kStepCount, 1, max_blocks, cap, s,
                          i_ref + (size_t) r * cap, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<int32_t> ta = down(i_rows, (size_t) rows * cap), tb = down(i_ref, (size_t) rows * cap);
    bool tsame = true;
    for (int r = 0; r < rows; ++r) {
        const int64_t w = steps[(size_t) r * k::kStepCount + k::kStepWidth];
        tsame = tsame && std::memcmp(ta.data() + (size_t) r * cap, tb.data() + (size_t) r * cap, (size_t) w * 4) == 0;
    }
    std::snprintf(name, sizeof name, "qsa_block_topk over %d rows == one call per row", rows);
    report(name, tsame);
}

// ---- 2. the decode attention ----
void attn_case(int rows, bool int8) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx_max = 5000, pages = (ctx_max + PS - 1) / PS, prow = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(ctx_max, s);
    std::mt19937 rng(23 + rows + int8);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    k::QsaAttnPoolsRows pr;
    pr.n = rows;
    std::vector<float> q((size_t) rows * NH * HD);
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> ids((size_t) rows * cap, 0), steps((size_t) rows * k::kStepCount, 0);
    for (int r = 0; r < rows; ++r) {
        k::QsaAttnPools& pl = pr.p[r];
        if (int8) {
            std::vector<int8_t> kq((size_t) prow * HD), vq((size_t) prow * HD);
            std::vector<uint16_t> ks((size_t) prow * (HD / 64)), vs(ks.size());
            for (auto& x : kq) x = (int8_t) code(rng);
            for (auto& x : vq) x = (int8_t) code(rng);
            for (auto& x : ks) x = f2h(sc(rng));
            for (auto& x : vs) x = f2h(sc(rng));
            pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs);
        } else {
            std::vector<uint16_t> kh((size_t) prow * HD), vh(kh.size());
            for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
            for (auto& x : vh) x = f2h(nd(rng));
            pl.k_pool = up(kh); pl.v_pool = up(vh);
        }
        std::vector<int32_t> table(pages);
        for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
        std::shuffle(table.begin(), table.end(), rng);   // each row's pool has its own page order
        pl.page_table = up(table);
        const int64_t nkv = 900 + 641 * r + (r % 2) * 3;
        const int64_t w = k::qsa_selection_width(nkv, s);
        std::vector<int32_t> all((size_t) nkv);
        for (int64_t c = 0; c < nkv; ++c) all[c] = (int32_t) c;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + w);
        std::copy(all.begin(), all.begin() + w, ids.begin() + (size_t) r * cap);
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) (nkv - 1);
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) w;
    }
    const float* d_q = up(q);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const int64_t scr = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    float *scratch = nullptr, *d_rows = nullptr, *d_ref = nullptr;
    ck(cudaMalloc(&scratch, (size_t) rows * scr * 4), "malloc");
    const size_t n = (size_t) rows * NH * HD;
    ck(cudaMalloc(&d_rows, n * 4), "malloc");
    ck(cudaMalloc(&d_ref, n * 4), "malloc");
    ck(cudaMemset(d_rows, 0, n * 4), "memset");
    ck(cudaMemset(d_ref, 0, n * 4), "memset");
    k::qsa_decode_attn_batch_rows(d_q, pr, d_ids, d_steps, cap, s, scratch, d_rows, rows, nullptr);
    for (int r = 0; r < rows; ++r)
        k::qsa_decode_attn_batch(d_q + (size_t) r * NH * HD, pr.p[r], d_ids + (size_t) r * cap, d_steps + (size_t) r * k::kStepCount, cap,
                                 s, scratch + (size_t) r * scr, d_ref + (size_t) r * NH * HD, 1, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> a = down(d_rows, n), b = down(d_ref, n);
    char name[96];
    std::snprintf(name, sizeof name, "qsa_decode_attn_batch_rows, %d rows, %s pools (own pools each)", rows, int8 ? "int8" : "fp16");
    report(name, std::memcmp(a.data(), b.data(), n * 4) == 0);
}

// ---- 3. the GDN recurrence ----
void gdn_case(const std::vector<int>& ntok, bool commit) {
    const int S = 128, h_k = 16, h_v = 48;   // the artifact's geometry
    const int qk = S * h_k, C = 2 * qk + S * h_v, vd = S * h_v;
    const float eps = 1e-6f;
    int T = 0;
    for (int n : ntok) T += n;
    const int G = (int) ntok.size();
    std::mt19937 rng(31 + T * 7 + G + commit);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h((size_t) T * C), gate((size_t) T * h_v), beta((size_t) T * h_v), z((size_t) T * vd), gamma(S);
    for (auto& v : h) v = nd(rng) * 0.1f;
    for (auto& v : gate) v = -(0.5f + 3.0f * (float) (rng() % 100) / 100.0f);
    for (auto& v : beta) v = (float) (rng() % 100) / 100.0f;
    for (auto& v : z) v = nd(rng);
    for (auto& v : gamma) v = 1.0f + 0.1f * nd(rng);
    const size_t st_n = (size_t) S * h_v * S;
    std::vector<std::vector<float>> st0(G);
    std::vector<float*> st_g(G), st_r(G);
    std::vector<int32_t*> keep(G);
    k::GdnGroups gg;
    gg.n = G;
    int first = 0;
    for (int i = 0; i < G; ++i) {
        st0[i].resize(st_n);
        for (auto& v : st0[i]) v = nd(rng) * 0.1f;
        st_g[i] = up(st0[i]);
        st_r[i] = up(st0[i]);
        const int32_t kp = commit ? ntok[i] : 0;   // a commit group keeps all of its rows here
        keep[i] = up(std::vector<int32_t>{kp});
        gg.state[i] = st_g[i];
        gg.keep[i] = commit ? keep[i] : nullptr;
        gg.first[i] = first;
        gg.ntok[i] = ntok[i];
        first += ntok[i];
    }
    const float* d_h = up(h);
    const float* d_gate = up(gate);
    const float* d_beta = up(beta);
    const float* d_z = up(z);
    const float* d_gm = up(gamma);
    float *d_y = nullptr, *d_yr = nullptr;
    ck(cudaMalloc(&d_y, (size_t) T * vd * 4), "malloc");
    ck(cudaMalloc(&d_yr, (size_t) T * vd * 4), "malloc");
    ck(cudaMemset(d_y, 0, (size_t) T * vd * 4), "memset");
    ck(cudaMemset(d_yr, 0, (size_t) T * vd * 4), "memset");
    k::gdn_step_norm_groups(gg, d_h, C, d_gate, d_beta, d_z, d_gm, eps, d_y, h_k, h_v, commit, nullptr);
    for (int i = 0; i < G; ++i) {
        const int f = gg.first[i];
        // the engine's per-slot call: a window group runs its rows with all outputs; a commit group (1 row) keeps them
        k::gdn_step_norm_multi(st_r[i], d_h + (size_t) f * C, C, d_gate + (size_t) f * h_v, d_beta + (size_t) f * h_v,
                               d_z + (size_t) f * vd, d_gm, eps, d_yr + (size_t) f * vd, h_k, h_v, ntok[i],
                               commit ? keep[i] : nullptr, nullptr, 0);
    }
    ck(cudaDeviceSynchronize(), "sync");
    bool same = true;
    for (int i = 0; i < G; ++i) {
        const std::vector<float> a = down(st_g[i], st_n), b = down(st_r[i], st_n);
        same = same && std::memcmp(a.data(), b.data(), st_n * 4) == 0;
        if (!commit) same = same && std::memcmp(a.data(), st0[i].data(), st_n * 4) == 0;   // a window leaves the state alone
    }
    if (!commit) {
        const std::vector<float> a = down(d_y, (size_t) T * vd), b = down(d_yr, (size_t) T * vd);
        same = same && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    }
    char name[96], rows[64] = "";
    for (int i = 0; i < G && i < 8; ++i) std::snprintf(rows + std::strlen(rows), sizeof rows - std::strlen(rows), "%s%d", i ? "," : "", ntok[i]);
    std::snprintf(name, sizeof name, "gdn_step_norm_groups %s, groups of %s rows", commit ? "commit" : "window", rows);
    report(name, same);
}
// ---- 4. the GDN conv (cuda, batch c4/c8) ----
void conv_case(const std::vector<int>& ntok, bool commit) {
    const int S = 128, h_k = 16, h_v = 32;   // Qwen4-35B-A3B: 2 * 16 q/k heads + 32 v heads of 128
    const int C = (2 * h_k + h_v) * S;
    const float eps = 1e-6f;
    int T = 0;
    for (int n : ntok) T += n;
    const int G = (int) ntok.size();
    std::mt19937 rng(57 + T * 5 + G + commit);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkv((size_t) T * C), w((size_t) C * 4);
    for (auto& v : qkv) v = nd(rng);
    for (auto& v : w) v = 0.3f * nd(rng);
    const float* d_qkv = up(qkv);
    const float* d_w = up(w);
    std::vector<std::vector<float>> h0(G);
    std::vector<float*> hg(G), hr(G);
    k::GdnConvGroups cg;
    cg.n = G;
    int first = 0;
    for (int i = 0; i < G; ++i) {
        h0[i].resize((size_t) C * 3);
        for (auto& v : h0[i]) v = nd(rng);
        hg[i] = up(h0[i]);
        hr[i] = up(h0[i]);
        cg.hist[i] = hg[i];
        cg.first[i] = first;
        cg.ntok[i] = ntok[i];
        first += ntok[i];
    }
    float *d_y = nullptr, *d_yr = nullptr;
    ck(cudaMalloc(&d_y, (size_t) T * C * 4), "malloc");
    ck(cudaMalloc(&d_yr, (size_t) T * C * 4), "malloc");
    ck(cudaMemset(d_y, 0, (size_t) T * C * 4), "memset");
    ck(cudaMemset(d_yr, 0, (size_t) T * C * 4), "memset");
    const bool took = k::gdn_conv_l2_groups(cg, d_qkv, d_w, d_y, C, 2 * h_k, eps, commit, nullptr);
    for (int i = 0; i < G; ++i)   // the engine's per-run calls
        k::gdn_conv_l2_multi(hr[i], d_qkv + (size_t) cg.first[i] * C, d_w, d_yr + (size_t) cg.first[i] * C, C, 2 * h_k, eps,
                             ntok[i], nullptr, 0, commit);
    ck(cudaDeviceSynchronize(), "sync");
    bool same = took;
    for (int i = 0; i < G; ++i) {
        const std::vector<float> a = down(hg[i], (size_t) C * 3), b = down(hr[i], (size_t) C * 3);
        same = same && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    }
    const std::vector<float> a = down(d_y, (size_t) T * C), b = down(d_yr, (size_t) T * C);
    same = same && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    char name[96], rows[64] = "";
    for (int i = 0; i < G && i < 8; ++i) std::snprintf(rows + std::strlen(rows), sizeof rows - std::strlen(rows), "%s%d", i ? "," : "", ntok[i]);
    std::snprintf(name, sizeof name, "gdn_conv_l2_groups %s, groups of %s rows", commit ? "commit" : "window", rows);
    report(name, same);
}
// ---- 5. the int8 K/V append (cuda, batch c4/c8) ----
void kvq8_case(const std::vector<int>& ntok) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int NKV = (int) s.n_head_kv, HD = (int) s.head_dim, PS = (int) s.page_size, G = (int) ntok.size();
    const int cells = 4 * PS > 64 ? 4 * PS : 64, pages = (cells + PS - 1) / PS, groups = HD / 64;
    int T = 0;
    for (int n : ntok) T += n;
    std::mt19937 rng(91 + T * 3 + G);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> kc((size_t) T * NKV * HD), vc((size_t) T * NKV * HD);
    for (auto& v : kc) v = nd(rng);
    for (auto& v : vc) v = nd(rng) * 2.f;
    for (int i = 0; i < NKV * HD; ++i) kc[i] = 0.f;   // an all-zero group: the zero-scale branch
    std::vector<int32_t> step((size_t) T * k::kStepCount, 0);
    const float* d_kc = up(kc);
    const float* d_vc = up(vc);
    const size_t qn = (size_t) pages * NKV * PS * HD, sn = (size_t) pages * NKV * PS * groups;
    // per group and arm: device pools, a page table (one page not resident: -1), a "host" copy (device memory here)
    struct Arm { int8_t *kq, *vq, *hkq, *hvq; uint16_t *ks, *vs, *hks, *hvs; };
    std::vector<Arm> ag(G), ar(G);
    std::vector<int32_t*> tab(G);
    auto zalloc = [](size_t b) { void* p = nullptr; ck(cudaMalloc(&p, b), "malloc"); ck(cudaMemset(p, 0, b), "memset"); return p; };
    k::KvQ8Groups kg;
    kg.n = G;
    int first = 0;
    for (int i = 0; i < G; ++i) {
        for (Arm* a : {&ag[i], &ar[i]}) {
            a->kq = (int8_t*) zalloc(qn); a->vq = (int8_t*) zalloc(qn); a->hkq = (int8_t*) zalloc(qn); a->hvq = (int8_t*) zalloc(qn);
            a->ks = (uint16_t*) zalloc(sn * 2); a->vs = (uint16_t*) zalloc(sn * 2); a->hks = (uint16_t*) zalloc(sn * 2); a->hvs = (uint16_t*) zalloc(sn * 2);
        }
        std::vector<int32_t> t(pages);
        for (int p = 0; p < pages; ++p) t[p] = (pages - 1 - p);
        if (pages > 1) t[1] = -1;
        tab[i] = up(t);
        for (int j = 0; j < ntok[i]; ++j) step[(size_t) (first + j) * k::kStepCount + k::kStepPos] = (int32_t) ((i * 7 + j * (PS + 1)) % cells);
        first += ntok[i];
    }
    const int32_t* d_step = up(step);
    first = 0;
    for (int i = 0; i < G; ++i) {
        kg.k_q[i] = ag[i].kq; kg.v_q[i] = ag[i].vq; kg.k_scale[i] = ag[i].ks; kg.v_scale[i] = ag[i].vs; kg.table[i] = tab[i];
        kg.step[i] = d_step + (size_t) first * k::kStepCount;
        kg.kcur[i] = d_kc + (size_t) first * NKV * HD; kg.vcur[i] = d_vc + (size_t) first * NKV * HD;
        kg.host[i].k_q = ag[i].hkq; kg.host[i].v_q = ag[i].hvq; kg.host[i].k_scale = ag[i].hks; kg.host[i].v_scale = ag[i].hvs;
        kg.ntok[i] = ntok[i];
        k::KvHostPools hr;
        hr.k_q = ar[i].hkq; hr.v_q = ar[i].hvq; hr.k_scale = ar[i].hks; hr.v_scale = ar[i].hvs;
        if (ntok[i] > 1)   // the engine's per-run calls
            k::kv_append_q8_steps(ar[i].kq, ar[i].vq, ar[i].ks, ar[i].vs, tab[i], kg.step[i], k::kStepCount, kg.kcur[i], kg.vcur[i],
                                  NKV * HD, ntok[i], s, nullptr, &hr);
        else
            k::kv_append_q8_step(ar[i].kq, ar[i].vq, ar[i].ks, ar[i].vs, tab[i], kg.step[i], kg.kcur[i], kg.vcur[i], s, nullptr, &hr);
        first += ntok[i];
    }
    const bool took = k::kv_append_q8_groups(kg, k::kStepCount, NKV * HD, s, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    bool same = took;
    for (int i = 0; i < G; ++i) {
        for (auto pr : {std::make_pair(ag[i].kq, ar[i].kq), std::make_pair(ag[i].vq, ar[i].vq), std::make_pair(ag[i].hkq, ar[i].hkq),
                        std::make_pair(ag[i].hvq, ar[i].hvq)}) {
            const std::vector<int8_t> a = down(pr.first, qn), b = down(pr.second, qn);
            same = same && std::memcmp(a.data(), b.data(), qn) == 0;
        }
        for (auto pr : {std::make_pair(ag[i].ks, ar[i].ks), std::make_pair(ag[i].vs, ar[i].vs), std::make_pair(ag[i].hks, ar[i].hks),
                        std::make_pair(ag[i].hvs, ar[i].hvs)}) {
            const std::vector<uint16_t> a = down(pr.first, sn), b = down(pr.second, sn);
            same = same && std::memcmp(a.data(), b.data(), sn * 2) == 0;
        }
    }
    char name[96], rows[64] = "";
    for (int i = 0; i < G && i < 8; ++i) std::snprintf(rows + std::strlen(rows), sizeof rows - std::strlen(rows), "%s%d", i ? "," : "", ntok[i]);
    std::snprintf(name, sizeof name, "kv_append_q8_groups, groups of %s rows", rows);
    report(name, same);
}

// ---- 6. the QSA indexer append (cuda, batch c4/c8) ----
void idx_case(const std::vector<int>& ntok) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int D = (int) s.idx_dim, R = (int) s.idx_block, G = (int) ntok.size();
    const int MC = 256;   // capacity in cells
    const size_t prows = (size_t) (MC / R + 1) * D, trows = (size_t) (R - 1) * D;
    int T = 0;
    for (int n : ntok) T += n;
    std::mt19937 rng(123 + T * 11 + G);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> raw((size_t) T * D), gamma(D);
    for (auto& v : raw) v = nd(rng);
    for (auto& v : gamma) v = 1.0f + 0.1f * nd(rng);
    std::vector<int32_t> step((size_t) T * k::kStepCount, 0);
    const float* d_raw = up(raw);
    const float* d_gm = up(gamma);
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    k::RopeScaling sc;
    struct St { float *tail, *dead, *pooled; int32_t* bpos; };
    std::vector<St> sg(G), sr(G);
    k::QsaIndexerSlots sl;
    sl.n = G;
    int first = 0;
    for (int i = 0; i < G; ++i) {
        // a slot mid-sequence: its own start position (any phase within a block), its tail / pooled seeded alike
        std::vector<float> t0(trows), p0(prows), d0(D);
        for (auto& v : t0) v = nd(rng);
        for (auto& v : p0) v = nd(rng);
        for (auto& v : d0) v = nd(rng);
        const int pos0 = 9 + 5 * i;
        for (St* a : {&sg[i], &sr[i]}) {
            a->tail = up(t0); a->pooled = up(p0); a->dead = up(d0); a->bpos = up(std::vector<int32_t>{(pos0 / R) * R});
        }
        for (int j = 0; j < ntok[i]; ++j) step[(size_t) (first + j) * k::kStepCount + k::kStepPos] = pos0 + j;
        first += ntok[i];
    }
    const int32_t* d_step = up(step);
    first = 0;
    for (int i = 0; i < G; ++i) {
        sl.raw[i] = d_raw + (size_t) first * D;
        sl.pos[i] = d_step + (size_t) first * k::kStepCount + k::kStepPos;
        sl.tail[i] = sg[i].tail; sl.dead[i] = sg[i].dead; sl.pooled[i] = sg[i].pooled; sl.block_pos[i] = sg[i].bpos;
        sl.n_steps[i] = ntok[i]; sl.max_cells[i] = MC;
        const k::QsaIndexerBuffers ib{sr[i].tail, sr[i].dead, sr[i].pooled, sr[i].bpos};
        if (ntok[i] > 1)   // the engine's per-run calls
            k::native_qsa_indexer_append_steps(sl.raw[i], sl.pos[i], k::kStepCount, ntok[i], 0, d_gm, 1e-6f, ib, s, MC, sc, cs);
        else
            k::native_qsa_indexer_append(sl.raw[i], sl.pos[i], 0, d_gm, 1e-6f, ib, s, MC, sc, cs);
        first += ntok[i];
    }
    const bool took = k::native_qsa_indexer_append_slots(sl, k::kStepCount, d_gm, 1e-6f, s, sc, cs);
    ck(cudaStreamSynchronize(cs), "sync");
    bool same = took;
    for (int i = 0; i < G; ++i) {
        const std::vector<float> a1 = down(sg[i].tail, trows), b1 = down(sr[i].tail, trows), a2 = down(sg[i].pooled, prows),
                                 b2 = down(sr[i].pooled, prows), a3 = down(sg[i].dead, (size_t) D), b3 = down(sr[i].dead, (size_t) D);
        const std::vector<int32_t> a4 = down(sg[i].bpos, 1), b4 = down(sr[i].bpos, 1);
        same = same && std::memcmp(a1.data(), b1.data(), trows * 4) == 0 && std::memcmp(a2.data(), b2.data(), prows * 4) == 0 &&
               std::memcmp(a3.data(), b3.data(), (size_t) D * 4) == 0 && a4[0] == b4[0];
    }
    ck(cudaStreamDestroy(cs), "stream");
    char name[96], rows[64] = "";
    for (int i = 0; i < G && i < 8; ++i) std::snprintf(rows + std::strlen(rows), sizeof rows - std::strlen(rows), "%s%d", i ? "," : "", ntok[i]);
    std::snprintf(name, sizeof name, "native_qsa_indexer_append_slots, groups of %s rows", rows);
    report(name, same);
}
}  // namespace

int main() {
    std::printf("batch rows parity (#2234 kernels against the per-row launches)\n");
    for (int r : {1, 2, 4, 8}) scores_case(r);
    for (int r : {1, 3, 8}) {
        attn_case(r, true);
        attn_case(r, false);
    }
    gdn_case({1}, false);
    gdn_case({1, 1, 1, 1}, false);
    gdn_case({2, 2, 2, 2}, false);
    gdn_case({1, 3, 2, 1, 1}, false);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1}, false);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false);                   // 9..16 slots (kGdnGroupsMax 16, the q4_lite batch path)
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false);
    gdn_case({2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1}, false);
    gdn_case({1}, true);
    gdn_case({1, 1, 1, 1}, true);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1}, true);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1, 1}, true);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, true);
    conv_case({1}, false);
    conv_case({1, 1, 1, 1}, false);
    conv_case({2, 2, 2, 2}, false);
    conv_case({1, 3, 2, 1, 1}, false);
    conv_case({1, 1, 1, 1, 1, 1, 1, 1}, false);
    conv_case({4, 4}, false);
    conv_case({2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1}, false);
    conv_case({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false);
    conv_case({1, 1, 1, 1}, true);
    conv_case({1, 1, 1, 1, 1, 1, 1, 1}, true);
    conv_case({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, true);
    {   // a commit with two groups on one history is refused (the caller keeps its per-run calls)
        k::GdnConvGroups cg;
        float* any = nullptr;
        ck(cudaMalloc(&any, 64 * 128 * 3 * 4), "malloc");
        cg.n = 2; cg.hist[0] = cg.hist[1] = any; cg.first[1] = 1; cg.ntok[0] = cg.ntok[1] = 1;
        report("gdn_conv_l2_groups refuses a commit with a shared history",
               !k::gdn_conv_l2_groups(cg, any, any, any, 64 * 128, 32, 1e-6f, true, nullptr));
    }
    for (const auto& g : std::vector<std::vector<int>>{{1}, {1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2}, {1, 3, 2, 1, 1},
                                                       {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}}) {
        kvq8_case(g);
        idx_case(g);
    }
    std::printf("%s\n", bad ? "batch_rows_parity: FAILED" : "batch_rows_parity: ok");
    return bad ? 1 : 0;
}
