// src/kernels/batch_rows_parity.cpp - the batch window's one-launch-for-all-rows kernels (#2234, STRATA_BATCH_ATTN_ROWS /
// STRATA_BATCH_GDN_GROUPS) against the per-row launches they replace, bitwise (GPU, synthetic, no model).
//
//   1. qsa_block_scores_rows   == qsa_block_scores, one call per row, each row with its OWN indexer keys;
//   2. qsa_decode_attn_batch_rows == qsa_decode_attn_batch, one call per row, each row over its OWN K/V pools
//      (int8 codes + scales, and fp16);
//   3. gdn_step_norm_groups    == gdn_step_norm_multi, one call per slot group, in the window (all outputs, the state
//      untouched) and in the 1-row commit (the state written after `keep` tokens).
// Every case compares with memcmp, not a tolerance. Usage: batch_rows_parity
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/geometry.hpp"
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
void scores_case(int rows, int split = 0) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = 4096;   // 16 distinct positions through 15655 at four cells per block
    std::mt19937 rng(11 + rows);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float*> pooled(rows), dead(rows);
    std::vector<float> q((size_t) rows * s.idx_n_head * s.idx_dim);
    for (auto& x : q) x = nd(rng);
    std::vector<int32_t> steps((size_t) rows * k::kStepCount);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> p((size_t) max_blocks * s.idx_dim), d((size_t) s.idx_dim);
        for (auto& x : p) x = nd(rng);
        for (auto& x : d) x = nd(rng);
        pooled[r] = up(p);
        dead[r] = up(d);
        const int64_t pos = 700 + 997 * r + (r % 3) * 5;   // different lengths, and an incomplete block at the tail
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) pos;
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) (pos + 1);
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    float* d_q = up(q);
    int32_t* d_steps = up(steps);
    float *d_rows = nullptr, *d_ref = nullptr;
    const size_t n = (size_t) rows * max_blocks;
    ck(cudaMalloc(&d_rows, n * 4), "malloc");
    ck(cudaMalloc(&d_ref, n * 4), "malloc");
    ck(cudaMemset(d_rows, 0, n * 4), "memset");
    ck(cudaMemset(d_ref, 0, n * 4), "memset");
    auto keys = [&](int r) { return k::QsaScoreKeys{pooled[r], dead[r]}; };
    if (split) k::qsa_block_scores_window(0, split, keys, d_q, d_steps, max_blocks, s, d_rows, nullptr);
    k::qsa_block_scores_window(split, rows, keys, d_q, d_steps, max_blocks, s, d_rows, nullptr);
    for (int r = 0; r < rows; ++r)
        k::qsa_block_scores(pooled[r], dead[r], d_q + (size_t) r * s.idx_n_head * s.idx_dim, d_steps + (size_t) r * k::kStepCount, 1,
                            max_blocks, s, d_ref + (size_t) r * max_blocks, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> a = down(d_rows, n), b = down(d_ref, n);
    char name[96];
    std::snprintf(name, sizeof name, "qsa_block_scores_rows, %d rows (own keys each, split %d)", rows, split);
    report(name, std::memcmp(a.data(), b.data(), n * 4) == 0);
    // the window selects with one top-k launch over all rows (row-independent) where the per-row path ran one per row
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    int32_t *i_rows = nullptr, *i_ref = nullptr;
    ck(cudaMalloc(&i_rows, (size_t) rows * cap * 4), "malloc");
    ck(cudaMalloc(&i_ref, (size_t) rows * cap * 4), "malloc");
    ck(cudaMemset(i_rows, 0, (size_t) rows * cap * 4), "memset");
    ck(cudaMemset(i_ref, 0, (size_t) rows * cap * 4), "memset");
    k::qsa_block_topk(d_rows, d_steps, rows, max_blocks, cap, s, i_rows, nullptr);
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
    for (int r = 0; r < rows; ++r) {
        ck(cudaFree(pooled[r]), "free pooled");
        ck(cudaFree(dead[r]), "free dead");
    }
    ck(cudaFree(d_q), "free queries");
    ck(cudaFree(d_steps), "free steps");
    ck(cudaFree(d_rows), "free scores");
    ck(cudaFree(d_ref), "free reference scores");
    ck(cudaFree(i_rows), "free ids");
    ck(cudaFree(i_ref), "free reference ids");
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
        const int64_t nkv = 900 + 641 * (r % 6) + (r % 2) * 3;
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
    if (!commit) {
        // Also verify bit-exact fused Q8_1 quantization (gdn_step_norm_groups_q8 vs per-group gdn_step_norm_multi + xq_out)
        constexpr size_t kQ81Bytes = 36;   // half2 ds (4 B) + int8_t qs[32] (32 B)
        const size_t row_q8_bytes = (size_t) (vd / 32) * kQ81Bytes;
        const size_t total_q8_bytes = (size_t) T * row_q8_bytes;
        uint8_t *d_xq = nullptr, *d_xqr = nullptr;
        ck(cudaMalloc(&d_xq, total_q8_bytes), "malloc xq");
        ck(cudaMalloc(&d_xqr, total_q8_bytes), "malloc xqr");
        ck(cudaMemset(d_xq, 0x5a, total_q8_bytes), "memset xq");
        ck(cudaMemset(d_xqr, 0xa5, total_q8_bytes), "memset xqr");
        ck(cudaMemset(d_y, 0, (size_t) T * vd * 4), "memset y");
        ck(cudaMemset(d_yr, 0, (size_t) T * vd * 4), "memset yr");
        k::gdn_step_norm_groups_q8(gg, d_h, C, d_gate, d_beta, d_z, d_gm, eps, d_y, h_k, h_v, false, nullptr, false, d_xq);
        for (int i = 0; i < G; ++i) {
            const int f = gg.first[i];
            k::gdn_step_norm_multi(st_r[i], d_h + (size_t) f * C, C, d_gate + (size_t) f * h_v, d_beta + (size_t) f * h_v,
                                   d_z + (size_t) f * vd, d_gm, eps, d_yr + (size_t) f * vd, h_k, h_v, ntok[i],
                                   nullptr, nullptr, 0, d_xqr + (size_t) f * row_q8_bytes);
        }
        ck(cudaDeviceSynchronize(), "sync q8");
        const std::vector<float> ya = down(d_y, (size_t) T * vd), yb = down(d_yr, (size_t) T * vd);
        const std::vector<uint8_t> qa = down(d_xq, total_q8_bytes), qb = down(d_xqr, total_q8_bytes);
        const bool qsame = std::memcmp(ya.data(), yb.data(), ya.size() * 4) == 0 &&
                           std::memcmp(qa.data(), qb.data(), total_q8_bytes) == 0;
        std::snprintf(name, sizeof name, "gdn_step_norm_groups_q8 window, groups of %s rows", rows);
        report(name, qsame);
        cudaFree(d_xq);
        cudaFree(d_xqr);
    }
}
// Grouped conv must match the same per-slot calls, including self-commit history writes.
void conv_case(const std::vector<int>& ntok, bool commit) {
    constexpr int C = 512, QH = 2;
    int T = 0;
    for (int n : ntok) T += n;
    std::mt19937 rng(91 + T + (int) ntok.size() + commit);
    std::normal_distribution<float> nd(0.f, 0.2f);
    std::vector<float> qkv((size_t) T * C), w((size_t) C * 4);
    for (float& v : qkv) v = nd(rng);
    for (float& v : w) v = nd(rng);
    const float* dq = up(qkv); const float* dw = up(w);
    float *out = nullptr, *ref = nullptr;
    ck(cudaMalloc(&out, (size_t) T * C * sizeof(float)), "conv out");
    ck(cudaMalloc(&ref, (size_t) T * C * sizeof(float)), "conv ref");
    k::GdnConvGroups groups;
    std::vector<float*> original, ref_hist;
    int first = 0;
    for (int n : ntok) {
        std::vector<float> hist((size_t) C * 3);
        for (float& v : hist) v = nd(rng);
        groups.conv[groups.n] = up(hist);
        ref_hist.push_back(up(hist));
        original.push_back(up(hist));
        groups.first[groups.n] = first;
        groups.ntok[groups.n++] = n;
        first += n;
    }
    k::gdn_conv_l2_groups(groups, dq, dw, out, C, QH, 1e-6f, commit, nullptr);
    for (int i = 0; i < groups.n; ++i) {
        const int f = groups.first[i];
        k::gdn_conv_l2_multi(ref_hist[i], dq + (size_t) f * C, dw, ref + (size_t) f * C,
                             C, QH, 1e-6f, groups.ntok[i], nullptr, 0, commit);
    }
    ck(cudaDeviceSynchronize(), "conv sync");
    const auto a = down(out, (size_t) T * C), b = down(ref, (size_t) T * C);
    bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    for (int i = 0; i < groups.n; ++i) {
        const auto x = down(groups.conv[i], (size_t) C * 3), y = down(ref_hist[i], (size_t) C * 3);
        same = same && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        if (!commit) {
            const auto z = down(original[i], (size_t) C * 3);
            same = same && std::memcmp(x.data(), z.data(), x.size() * sizeof(float)) == 0;
        }
        cudaFree(groups.conv[i]); cudaFree(ref_hist[i]); cudaFree(original[i]);
    }
    cudaFree((void*) dq); cudaFree((void*) dw); cudaFree(out); cudaFree(ref);
    char name[96];
    std::snprintf(name, sizeof name, "gdn_conv_l2_groups: %d groups, %d rows, commit=%d", groups.n, T, (int) commit);
    report(name, same);
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
static void set_plan_fast_env(const char* val) {
#ifdef _WIN32
    _putenv_s("STRATA_RESIDENT_PLAN_FAST", val ? val : "");
#else
    if (val && *val) setenv("STRATA_RESIDENT_PLAN_FAST", val, 1);
    else unsetenv("STRATA_RESIDENT_PLAN_FAST");
#endif
}

void indexed_plan_case(int T, int K, bool mixed, bool hits, bool bench) {
    const int N = T * K, NE = 256, cap = N;
    const int ptr_off = ((4 + (cap + 1) + 2 * cap) + 1) & ~1;
    const size_t words = (size_t)ptr_off + 5 * cap + 16;
    std::vector<int32_t> ids(N), res(NE), initial(words, 0x35353535);
    for (int i = 0; i < N; ++i) {
        const int row = i / K;
        ids[i] = (i % K) + (row % 7 == 0 ? 71 : row % 5 == 0 ? 30 : 0);
    }
    for (int e = 0; e < NE; ++e) res[e] = mixed && e % 3 == 0 ? -1 : e;
    const auto* d_ids = up(ids); const auto* d_res = up(res);
    int32_t* plan = nullptr; ck(cudaMalloc(&plan, words * sizeof(int32_t)), "indexed plan alloc");
    const uint8_t* base = reinterpret_cast<const uint8_t*>(uintptr_t(0x40000000));
    auto launch = [&] {
        if (hits) k::resident_hits_plan(d_ids, N, K, d_res, NE, base, nullptr, 4096, plan, cap, nullptr);
        else k::resident_plan(d_ids, N, K, d_res, NE, base, nullptr, 4096, plan, cap, nullptr, 0, nullptr, nullptr, mixed);
    };
    std::vector<int32_t> reference;
    bool same = true, valid = true;
    for (int mode = 0; mode <= 2; ++mode) {
        const char* modes[] = {"0", "1", "2"};
        set_plan_fast_env(modes[mode]);
        ck(cudaMemcpy(plan, initial.data(), words * sizeof(int32_t), cudaMemcpyHostToDevice), "indexed clear");
        launch(); ck(cudaDeviceSynchronize(), "indexed sync");
        auto p = down(plan, words);
        if (mode == 0) reference = p;
        if (mode == 1) same = (p == reference);
        if (mode == 2) {
            std::vector<std::vector<int>> expected(NE);
            for (int i = 0; i < N; ++i) if (res[ids[i]] >= 0) expected[ids[i]].push_back(i);
            int groups = 0, entries = 0, prev = N + 1, prev_first = -1;
            std::vector<bool> seen(NE, false);
            for (const auto& v : expected) { groups += !v.empty(); entries += (int)v.size(); }
            valid = p[0] == groups && p[1] == entries && p[2] == 0 && p[4] == 0 &&
                    p[4 + groups] == entries && p[ptr_off + 4 * cap] == entries;
            for (int g = 0; valid && g < groups; ++g) {
                unsigned long long ptr = 0;
                std::memcpy(&ptr, p.data() + ptr_off + 2 * g, sizeof ptr);
                if (ptr < uintptr_t(base) || (ptr - uintptr_t(base)) % 4096) { valid = false; break; }
                const auto e = (ptr - uintptr_t(base)) / 4096;
                if (e >= NE || seen[e]) { valid = false; break; }
                seen[e] = true;
                const int begin = p[4 + g], end = p[5 + g], count = end - begin;
                if (begin < 0 || end > entries || count <= 0 || count > prev || count != (int)expected[e].size()) { valid = false; break; }
                if (count == prev && expected[e][0] <= prev_first) valid = false;
                prev = count; prev_first = expected[e][0];
                for (int j = 0; j < count; ++j) {
                    int i = expected[e][j];
                    if (p[4 + cap + 1 + begin + j] != i || p[4 + 2 * cap + 1 + begin + j] != i / K) valid = false;
                }
            }
        }
        if (bench) {
            cudaEvent_t a, b; ck(cudaEventCreate(&a), "event create"); ck(cudaEventCreate(&b), "event create");
            for (int i = 0; i < 10; ++i) launch();
            ck(cudaEventRecord(a), "event start");
            for (int i = 0; i < 200; ++i) launch();
            ck(cudaEventRecord(b), "event stop"); ck(cudaEventSynchronize(b), "event sync");
            float ms = 0; ck(cudaEventElapsedTime(&ms, a, b), "event elapsed");
            std::printf("plan bench T=%d K=%d mode=%d %.3f us\n", T, K, mode, ms * 1000 / 200);
            cudaEventDestroy(a); cudaEventDestroy(b);
        }
    }
    set_plan_fast_env(nullptr);
    char name[128];
    std::snprintf(name, sizeof name, "indexed plan T=%d K=%d mixed=%d hits=%d: mode 1 / mode 2", T, K, mixed, hits);
    report(name, same && valid);
    cudaFree((void*)d_ids); cudaFree((void*)d_res); cudaFree(plan);
}

void indexed_plan_boundaries() {
    constexpr int K = 8;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(uintptr_t(0x40000000));
    bool same = true;
    for (int scenario = 0; scenario < 10; ++scenario) {
        if (scenario == 7) continue; // >1280 entries requires T>64
        const int N = 64, cap = N;
        const int ptr_off = ((4 + cap + 1 + 2 * cap) + 1) & ~1;
        const size_t words = ptr_off + 5 * cap + 16;
        const int ne = scenario == 5 ? 257 : 256;
        std::vector<int32_t> ids(N), res(ne), init(words, 0x35353535);
        std::vector<unsigned long long> offsets(ne);
        for (int e = 0; e < ne; ++e) { res[e] = e; offsets[e] = e * 6151ull; }
        for (int i = 0; i < N; ++i) ids[i] = i % 19;
        if (scenario < 4 || scenario >= 8) ids[9] = scenario & 1 ? ne : -1;
        if (scenario == 4) res[ids[9]] = -1;
        auto* di = up(ids); auto* dr = up(res); auto* doff = up(offsets);
        int32_t* plan = nullptr; ck(cudaMalloc(&plan, words * sizeof(int32_t)), "boundary plan");
        std::vector<uint32_t> marker(2, 0x12345678);
        auto* signals = up(marker);
        std::vector<int32_t> ref;
        std::vector<uint32_t> refsignals;
        for (int mode = 0; mode <= 2; ++mode) {
            const char* modes[] = {"0", "1", "2"}; set_plan_fast_env(modes[mode]);
            ck(cudaMemcpy(plan, init.data(), words * sizeof(int32_t), cudaMemcpyHostToDevice), "boundary init");
            ck(cudaMemcpy(signals, marker.data(), 2 * sizeof(uint32_t), cudaMemcpyHostToDevice), "boundary signals");
            uint32_t* skip = (scenario % 2 == 0) ? signals : nullptr;
            if (scenario == 9)
                k::resident_hits_plan(di, N, K, dr, ne, base, doff, 4096, plan, cap, nullptr);
            else
                k::resident_plan(di, N, K, dr, ne, base, doff, 4096, plan, cap, skip, 99, nullptr, signals + 1, scenario == 8);
            ck(cudaDeviceSynchronize(), "boundary sync");
            auto p = down(plan, words); auto s = down(signals, 2);
            if (mode == 0) { ref = p; refsignals = s; }
            else if (mode == 1 || (scenario != 6 && scenario < 8)) same = same && p == ref && s == refsignals;
            if (scenario < 5) {
                same = same && (skip ? s[0] == 0 && p == init && s[1] == marker[1] :
                    p[0] == 0 && p[1] == 0 && p[2] == 0 && s[1] == 1);
            }
        }
        cudaFree(di); cudaFree(dr); cudaFree(doff); cudaFree(plan); cudaFree(signals);
    }
    set_plan_fast_env(nullptr);
    report("indexed plan invalid / missing / skip / slot offset / dispatch fallback", same);
}
#endif
}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int max_plan_entries = (k::kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used > 512) ? 1024
        : (k::kVerifyMaxT > 16 ? 512 : (k::kVerifyMaxT > k::kVerifyNarrowT ? 256 : 128));
    if (argc == 2 && std::strcmp(argv[1], "--plan-bench") == 0) {
        for (int t : {16, 32, 64})
            if (t <= k::kVerifyMaxT && t * 8 <= max_plan_entries)
                indexed_plan_case(t, 8, false, false, true);
        return bad ? 1 : 0;
    }
#else
    (void) argc; (void) argv;
#endif
    std::printf("batch rows parity (#2234 kernels against the per-row launches)\n");
    for (int r : {1, 2, 4, 8}) scores_case(r);
    for (int r = 9; r <= 16; ++r) scores_case(r);
    scores_case(16, 3);   // the second window starts at a nonzero row and needs two launches
    for (int r : {1, 3, 8}) {
        attn_case(r, true);
        attn_case(r, false);
    }
    if (k::kAttnRowsMax >= 16) { attn_case(16, true); attn_case(16, false); }
    gdn_case({1}, false);
    gdn_case({1, 1, 1, 1}, false);
    gdn_case({2, 2, 2, 2}, false);
    gdn_case({1, 3, 2, 1, 1}, false);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1}, false);
    gdn_case({1}, true);
    gdn_case({1, 1, 1, 1}, true);
    gdn_case({1, 1, 1, 1, 1, 1, 1, 1}, true);
    conv_case({1, 2, 1, 3, 1}, false);
    conv_case({1, 1, 1, 1}, true);
    if (k::kVerifyMaxT >= 16) {
        gdn_case(std::vector<int>(16, 1), false);
        gdn_case(std::vector<int>(16, 1), true);
        conv_case(std::vector<int>(16, 1), false);
        conv_case(std::vector<int>(16, 1), true);
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    indexed_plan_boundaries();
    for (int t : {1, 8, 32, 64}) if (t <= k::kVerifyMaxT)
        for (int k : {8, 10}) if (t * k <= max_plan_entries)
            for (bool mixed : {false, true}) for (bool hits : {false, true})
                indexed_plan_case(t, k, mixed, hits, false);
#endif
    std::printf("%s\n", bad ? "batch_rows_parity: FAILED" : "batch_rows_parity: ok");
    return bad ? 1 : 0;
}
