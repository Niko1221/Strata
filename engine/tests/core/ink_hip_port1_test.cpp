// engine/tests/core/ink_hip_port1_test.cpp - the pure logic of the ink-port1 HIP switches (no GPU, no HIP).
//  - STRATA_INK_DEC_SPLITS: parsing, the per-row split count, the key ranges (every key in exactly one split), and a host model of the split-KV
//    online softmax (same walk and merge order as k3_flash_splitkv_part_dyn / _reduce_dyn): N splits agree with the double-precision reference to a
//    float tolerance, are deterministic run to run, and the shipped 4 is reproduced bit for bit when the row is below the threshold.
//    N != 4 is NOT bit-exact to 4 (reduction order); the test requires the tolerance, not equality.
//  - STRATA_INK_DEC_FUSE (ink-fuse): the bit-set parser, the row -> (segment, index, activation) map of the multi-input QKV gemv against the grids of the
//    three unfused launches, the thread layout of the router fusion against the loop of k_f32_gemv_hiocc, the last-block ticket protocol (exactly one last
//    block in every arrival order, the counter is zero again), the K/V head -> channel cover of the fused ShortConv, and the -0.0 + 0.0 rule of k / v rows.
//  - STRATA_INK_GFX11_FAST: the arch selection predicate (gfx1100..gfx1103 yes, gfx1151 / gfx1201 / gfx1030 no, EP-2 no, off by default).
//  - STRATA_INK_FAST_<NAME> (ink-fast): the bundle is exactly the five sub-switch bits (the plan of the bundle == the set the engine had before the split), each switch
//    alone gives its own bit and nothing else, anything but "1" is off, the classes (only FLUSH is exact), the visit-kind attention gate.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_port1.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::inkling2::port1;

namespace {
int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

// One head, one value dimension: score[k] for key k in [0, cur_pos], value[k]; optional sink logit (counted once, in split 0, wave 0).
// Mirrors k3_flash_splitkv_part_dyn (per-wave online softmax over kp = beg + wave, step 8, then the in-block merge over waves 0..7 in order) and
// k3_flash_splitkv_reduce_dyn (merge of the splits 0..n_eff-1 in order).  float arithmetic like the kernel (expf instead of __expf).
float split_attention(const std::vector<float>& score, const std::vector<float>& val, bool has_sink, float sink, int n_cfg, int swa_window, int cur_pos, int min_ctx) {
    const int n_eff = dec_splits_eff(n_cfg, swa_window, cur_pos, min_ctx);
    struct Part { float o, gmax, s; };
    std::vector<Part> parts(n_eff);
    for (int sp = 0; sp < n_eff; ++sp) {
        const SplitRange rg = dec_split_range(n_eff, sp, swa_window, cur_pos);
        float wmax[8], wsum[8], wo[8];
        for (int w = 0; w < 8; ++w) {
            float max_l = (sp == 0 && w == 0 && has_sink) ? sink : -1e30f;
            float sum_e = (sp == 0 && w == 0 && has_sink) ? 1.0f : 0.0f;
            float o = 0.0f;
            for (int kp = rg.beg + w; kp < rg.end; kp += 8) {
                const float nm = std::max(max_l, score[kp]);
                const float alpha = std::exp(max_l - nm);
                const float beta = std::exp(score[kp] - nm);
                o = std::fma(o, alpha, beta * val[kp]);
                sum_e = std::fma(sum_e, alpha, beta);
                max_l = nm;
            }
            wmax[w] = max_l; wsum[w] = sum_e; wo[w] = o;
        }
        float gmax = -1e30f;
        for (int w = 0; w < 8; ++w) gmax = std::max(gmax, wmax[w]);
        float tot = 0.0f, r = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wsum[w] > 0.0f) { const float wt = std::exp(wmax[w] - gmax); tot += wt * wsum[w]; r = std::fma(wt, wo[w], r); }
        parts[sp] = {r, gmax, tot};
    }
    float gmax = -1e30f;
    for (int s = 0; s < n_eff; ++s) gmax = std::max(gmax, parts[s].gmax);
    float tot = 0.0f, r = 0.0f;
    for (int s = 0; s < n_eff; ++s)
        if (parts[s].s > 0.0f) { const float wt = std::exp(parts[s].gmax - gmax); tot += wt * parts[s].s; r = std::fma(wt, parts[s].o, r); }
    return r / std::max(tot, 1e-30f);
}

double reference_attention(const std::vector<float>& score, const std::vector<float>& val, bool has_sink, float sink, int swa_window, int cur_pos) {
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    double mx = has_sink ? sink : -1e30;
    for (int k = k_start; k <= cur_pos; ++k) mx = std::max(mx, (double) score[k]);
    double tot = has_sink ? std::exp((double) sink - mx) : 0.0, o = 0.0;
    for (int k = k_start; k <= cur_pos; ++k) { const double e = std::exp((double) score[k] - mx); tot += e; o += e * val[k]; }
    return o / tot;
}
}  // namespace

const char* g_env_name[8]; const char* g_env_val[8]; int g_env_n = 0;
const char* fake_getenv(const char* n) {
    for (int i = 0; i < g_env_n; ++i) if (std::strcmp(g_env_name[i], n) == 0) return g_env_val[i];
    return nullptr;
}
void env_clear() { g_env_n = 0; }
void env_set(const char* n, const char* v) { g_env_name[g_env_n] = n; g_env_val[g_env_n] = v; ++g_env_n; }

void test_fast_bits() {
    // nothing set -> nothing on
    env_clear();
    CHECK(fast_bits_requested(fake_getenv) == 0u);
    CHECK(!fast_bundle_requested(fake_getenv));
    CHECK(fast_bits_requested(nullptr) == 0u);
    // the bundle == all five bits, and its plan is the set the engine had before the split (swa_fused, global attention, loop controllers, flush, chunk 2048)
    env_set("STRATA_INK_GFX11_FAST", "1");
    CHECK(fast_bits_requested(fake_getenv) == kFastAll && kFastAll == 31u);
    CHECK(fast_bundle_requested(fake_getenv));
    {
        const FastPlan p = fast_plan(fast_bits_requested(fake_getenv), nullptr);
        CHECK(p.swa_fused && p.attn_global && p.ctrl && p.flush && p.chunk == 2048);
        CHECK(p.chunk == gfx11_fast_chunk(nullptr));
        const FastPlan q = fast_plan(kFastAll, "4096");
        CHECK(q.chunk == 4096 && q.swa_fused && q.attn_global && q.ctrl && q.flush);
    }
    // bundle + sub-switches: the bundle wins (still all five)
    env_set("STRATA_INK_FAST_CHUNK", "1");
    CHECK(fast_bits_requested(fake_getenv) == kFastAll);
    // the bundle value must be exactly "1"
    env_clear(); env_set("STRATA_INK_GFX11_FAST", "0"); CHECK(fast_bits_requested(fake_getenv) == 0u);
    env_clear(); env_set("STRATA_INK_GFX11_FAST", "true"); CHECK(fast_bits_requested(fake_getenv) == 0u);
    env_clear(); env_set("STRATA_INK_GFX11_FAST", "11"); CHECK(fast_bits_requested(fake_getenv) == 0u);
    env_clear(); env_set("STRATA_INK_GFX11_FAST", ""); CHECK(fast_bits_requested(fake_getenv) == 0u);
    // each switch alone: its own bit only
    unsigned all = 0;
    for (int i = 0; i < 5; ++i) {
        env_clear(); env_set(kFastEnv[i], "1");
        const unsigned b = fast_bits_requested(fake_getenv);
        CHECK(b == kFastBitOf[i] && !fast_bundle_requested(fake_getenv));
        CHECK((all & b) == 0u);
        all |= b;
        env_clear(); env_set(kFastEnv[i], "0"); CHECK(fast_bits_requested(fake_getenv) == 0u);
        env_clear(); env_set(kFastEnv[i], "yes"); CHECK(fast_bits_requested(fake_getenv) == 0u);
    }
    CHECK(all == kFastAll);                                         // the five bits cover the bundle exactly once
    // all five written one by one == the bundle bits
    env_clear(); for (int i = 0; i < 5; ++i) env_set(kFastEnv[i], "1");
    CHECK(fast_bits_requested(fake_getenv) == kFastAll);
    // names: STRATA_INK_FAST_ + name
    for (int i = 0; i < 5; ++i) CHECK(std::string(kFastEnv[i]) == std::string("STRATA_INK_FAST_") + kFastNameOf[i]);
    // plans of single bits: one field each
    { const FastPlan p = fast_plan(kFastChunk, "1024");   CHECK(p.chunk == 1024 && !p.swa_fused && !p.attn_global && !p.ctrl && !p.flush); }
    { const FastPlan p = fast_plan(kFastChunk, nullptr);  CHECK(p.chunk == 2048); }
    { const FastPlan p = fast_plan(kFastAttnSwa, "1024"); CHECK(p.swa_fused && !p.attn_global && !p.ctrl && !p.flush && p.chunk == 0); }
    { const FastPlan p = fast_plan(kFastAttnGlobal, nullptr); CHECK(!p.swa_fused && p.attn_global && !p.ctrl && !p.flush && p.chunk == 0); }
    { const FastPlan p = fast_plan(kFastLoopCtrl, nullptr);   CHECK(!p.swa_fused && !p.attn_global && p.ctrl && !p.flush && p.chunk == 0); }
    { const FastPlan p = fast_plan(kFastFlush, nullptr);      CHECK(!p.swa_fused && !p.attn_global && !p.ctrl && p.flush && p.chunk == 0); }
    { const FastPlan p = fast_plan(0u, nullptr);              CHECK(!p.swa_fused && !p.attn_global && !p.ctrl && !p.flush && p.chunk == 0); }
    // classes: only FLUSH is exact; the attention bits are precision-changing; LOOPCTRL reduction-order; CHUNK unverified
    CHECK(fast_class(kFastFlush) == FastClass::Exact);
    CHECK(fast_class(kFastAttnSwa) == FastClass::Precision && fast_class(kFastAttnGlobal) == FastClass::Precision);
    CHECK(fast_class(kFastLoopCtrl) == FastClass::ReductionOrder);
    CHECK(fast_class(kFastChunk) == FastClass::Unverified);
    CHECK(fast_class(3u) == FastClass::Unverified);                 // not one bit
    CHECK(fast_bits_exact(0u) && fast_bits_exact(kFastFlush));
    for (int i = 0; i < 4; ++i) CHECK(!fast_bits_exact(kFastBitOf[i]) && !fast_bits_exact(kFastBitOf[i] | kFastFlush));
    CHECK(!fast_bits_exact(kFastAll));
    for (int i = 0; i < 5; ++i) CHECK(std::string(fast_class_name(kFastClassOf[i])).size() > 3);
    // visit-kind gate of the fused attention: SWA visits follow ATTN_SWA, global visits ATTN_GLOBAL
    for (unsigned b = 0; b <= kFastAll; ++b) {
        CHECK(fast_attn_visit(b, true) == ((b & kFastAttnSwa) != 0u));
        CHECK(fast_attn_visit(b, false) == ((b & kFastAttnGlobal) != 0u));
    }
    CHECK(fast_attn_visit(kFastAll, true) && fast_attn_visit(kFastAll, false));
    CHECK(!fast_attn_visit(0u, true) && !fast_attn_visit(0u, false));
}

int main() {
    // ---- parsing ----
    CHECK(!flag_on(nullptr)); CHECK(!flag_on("")); CHECK(!flag_on("0")); CHECK(!flag_on("11")); CHECK(!flag_on("true")); CHECK(flag_on("1"));
    CHECK(dec_splits_parse(nullptr) == 4); CHECK(dec_splits_parse("") == 4); CHECK(dec_splits_parse("0") == 4); CHECK(dec_splits_parse("4") == 4);
    CHECK(dec_splits_parse("8") == 8); CHECK(dec_splits_parse("16") == 16); CHECK(dec_splits_parse("32") == 32);
    CHECK(dec_splits_parse("5") == 4); CHECK(dec_splits_parse("64") == 4); CHECK(dec_splits_parse("-8") == 4); CHECK(dec_splits_parse("8x") == 4);
    CHECK(dec_splits_parse("99999999999999999999") == 4);
    CHECK(dec_splits_min_ctx_parse(nullptr) == 8192); CHECK(dec_splits_min_ctx_parse("") == 8192); CHECK(dec_splits_min_ctx_parse("0") == 0);
    CHECK(dec_splits_min_ctx_parse("1024") == 1024); CHECK(dec_splits_min_ctx_parse("x") == 8192); CHECK(dec_splits_min_ctx_parse("-1") == 8192);

    // ---- per-row split count ----
    CHECK(dec_splits_eff(4, 0, 100000, 8192) == 4);              // off
    CHECK(dec_splits_eff(16, 0, 8191, 8192) == 4);               // below the threshold
    CHECK(dec_splits_eff(16, 0, 8192, 8192) == 16);              // at it
    CHECK(dec_splits_eff(16, 1024, 100000, 8192) == 4);          // sliding-window visit keeps 4
    CHECK(dec_splits_eff(8, 0, 0, 0) == 8);                      // MIN_CTX=0: every global row
    CHECK(dec_splits_eff(16, 0, 20000, 8192) == dec_splits_eff(16, 0, 20000, 8192));   // a function of the row only

    // ---- every key of the window lies in exactly one split ----
    for (int n : {4, 8, 16, 32})
        for (int swa : {0, 1024})
            for (int pos : {0, 1, 5, 63, 64, 1023, 1024, 1025, 4095, 8191, 8192, 9000, 32767, 100003}) {
                const int k_start = (swa > 0 && pos >= swa) ? (pos - swa + 1) : 0;
                std::vector<int> cnt(pos + 1, 0);
                int prev_end = k_start;
                for (int sp = 0; sp < n; ++sp) {
                    const SplitRange r = dec_split_range(n, sp, swa, pos);
                    if (r.beg < r.end) {
                        CHECK(r.beg == prev_end);            // contiguous, in order
                        prev_end = r.end;
                    }
                    for (int k = std::max(r.beg, 0); k < std::min(r.end, pos + 1); ++k) ++cnt[k];
                }
                int bad = 0;
                for (int k = k_start; k <= pos; ++k) bad += (cnt[k] != 1);
                CHECK(bad == 0);
                CHECK(prev_end == pos + 1);
            }

    // ---- split-KV online softmax: tolerance to the reference, determinism, 4 reproduced bit for bit below the threshold ----
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    int cases = 0;
    double worst4 = 0.0, worst8 = 0.0, worst16 = 0.0, worst32 = 0.0;
    for (int pos : {100, 1500, 8191, 8192, 9000, 20000, 40000}) {
        std::vector<float> sc(pos + 1), v(pos + 1);
        for (int i = 0; i <= pos; ++i) { sc[i] = nd(rng); v[i] = nd(rng); }
        for (bool sink : {false, true}) {
            const double ref = reference_attention(sc, v, sink, 1.5f, 0, pos);
            const float a4 = split_attention(sc, v, sink, 1.5f, 4, 0, pos, 8192);
            const float a4b = split_attention(sc, v, sink, 1.5f, 4, 0, pos, 8192);
            CHECK(std::memcmp(&a4, &a4b, 4) == 0);                                   // deterministic
            for (int n : {8, 16, 32}) {
                const float an = split_attention(sc, v, sink, 1.5f, n, 0, pos, 8192);
                const float an2 = split_attention(sc, v, sink, 1.5f, n, 0, pos, 8192);
                CHECK(std::memcmp(&an, &an2, 4) == 0);                               // deterministic
                if (pos < 8192) CHECK(std::memcmp(&an, &a4, 4) == 0);                // below the threshold: the shipped 4, same bits
                const double err = std::fabs((double) an - ref) / (std::fabs(ref) + 1e-3);
                CHECK(err < 2e-5);
                (n == 8 ? worst8 : n == 16 ? worst16 : worst32) = std::max(n == 8 ? worst8 : n == 16 ? worst16 : worst32, err);
            }
            worst4 = std::max(worst4, std::fabs((double) a4 - ref) / (std::fabs(ref) + 1e-3));
            CHECK(std::fabs((double) a4 - ref) / (std::fabs(ref) + 1e-3) < 2e-5);
            ++cases;
        }
    }
    // a sliding-window row keeps 4 whatever N is
    {
        std::vector<float> sc(5001), v(5001);
        for (int i = 0; i <= 5000; ++i) { sc[i] = nd(rng); v[i] = nd(rng); }
        const float a = split_attention(sc, v, true, 0.5f, 4, 1024, 5000, 0);
        const float b = split_attention(sc, v, true, 0.5f, 32, 1024, 5000, 0);
        CHECK(std::memcmp(&a, &b, 4) == 0);
        CHECK(std::fabs((double) a - reference_attention(sc, v, true, 0.5f, 1024, 5000)) < 2e-5 * 8);
    }

    // ---- gfx11 fast set gate ----
    CHECK(gfx11_fast_arch("gfx1100")); CHECK(gfx11_fast_arch("gfx1101")); CHECK(gfx11_fast_arch("gfx1102")); CHECK(gfx11_fast_arch("gfx1103"));
    CHECK(gfx11_fast_arch("gfx1100:sramecc-:xnack-"));
    CHECK(!gfx11_fast_arch("gfx1151")); CHECK(!gfx11_fast_arch("gfx1150")); CHECK(!gfx11_fast_arch("gfx1201")); CHECK(!gfx11_fast_arch("gfx1030"));
    CHECK(!gfx11_fast_arch("gfx11000")); CHECK(!gfx11_fast_arch("gfx110")); CHECK(!gfx11_fast_arch("")); CHECK(!gfx11_fast_arch(nullptr));
    CHECK(gfx11_fast_applies("gfx1100", false, false, true));
    CHECK(gfx11_fast_applies("gfx1101:sramecc-:xnack-", false, false, true));
    CHECK(!gfx11_fast_applies("gfx1100", false, false, false));    // switch off: never
    CHECK(!gfx11_fast_applies("gfx1100", false, true, true));      // two-GPU split: never
    CHECK(!gfx11_fast_applies("gfx1100", true, false, true));      // a gfx1100 that reports integrated: no
    CHECK(gfx11_fast_applies("gfx1103", true, false, true));       // gfx1103 is an iGPU by construction
    CHECK(!gfx11_fast_applies("gfx1151", false, false, true));     // Strix Halo has its own gate
    CHECK(!gfx11_fast_applies("gfx1201", false, false, true));
    CHECK(gfx11_fast_chunk(nullptr) == 2048); CHECK(gfx11_fast_chunk("") == 2048); CHECK(gfx11_fast_chunk("4096") == 4096);
    CHECK(gfx11_fast_chunk("63") == 2048); CHECK(gfx11_fast_chunk("16385") == 2048); CHECK(gfx11_fast_chunk("x") == 2048); CHECK(gfx11_fast_chunk("64") == 64);

    // ---- STRATA_INK_DEC_FUSE ----
    CHECK(dec_fuse_parse(nullptr) == 0); CHECK(dec_fuse_parse("") == 0); CHECK(dec_fuse_parse("0") == 0); CHECK(dec_fuse_parse("1") == 1);
    CHECK(dec_fuse_parse("31") == 31); CHECK(dec_fuse_parse("16") == kFuseRouterMix); CHECK(dec_fuse_parse("32") == kFuseMoeTail); CHECK(dec_fuse_parse("63") == 63); CHECK(dec_fuse_parse("64") == 0); CHECK(dec_fuse_parse("255") == 0);
    CHECK(dec_fuse_parse("-1") == 0); CHECK(dec_fuse_parse("+1") == 0); CHECK(dec_fuse_parse("1x") == 0); CHECK(dec_fuse_parse("x") == 0);
    CHECK(dec_fuse_parse("0x3") == 0); CHECK(dec_fuse_parse(" 1") == 0); CHECK(dec_fuse_parse("99999999999999999999") == 0);
    CHECK((kFuseQkv | kFuseKvSconv | kFuseAttn | kFuseRouter | kFuseRouterMix | kFuseMoeTail) == kFuseAll);
    CHECK((kFuseRouterMix & kFuseMoeTail) == 0 && (kFuseAll & (kFuseAll + 1)) == 0);
    CHECK((kFuseQkv & kFuseKvSconv) == 0 && (kFuseKvSconv & kFuseAttn) == 0 && (kFuseAttn & kFuseRouter) == 0 && (kFuseRouter & kFuseRouterMix) == 0);

    {   // multi-input QKV gemv against the three unfused launches: qrg + sink grid (qrg_n + n_sink + 7) / 8, k grid (kv_dim + 7) / 8, v grid (kv_dim + 7) / 8
        struct Dims { int q, r, kv, ns; };
        const Dims dd[] = {{3072, 24 * 16, 1024, 24}, {3072, 24 * 8, 1024, 24}, {4096, 32 * 16, 1024, 32}, {2048, 16 * 16, 512, 16}};
        for (const Dims& d : dd) {
            CHECK(qkv_layout_ok(d.q, d.r, d.kv));
            const int qrg_n = 2 * d.q + d.r;
            const int nb = qkv_gemv_blocks(d.q, d.r, d.kv, d.ns);
            CHECK(nb == (qrg_n + d.kv * 2 + d.ns + 7) / 8);
            // the unfused launches: block counts differ only by the sink rows that moved behind the k / v rows
            CHECK(nb == (qrg_n + 7) / 8 + (d.kv + 7) / 8 * 2 + (d.ns + 7) / 8);
            int per_seg[6] = {0, 0, 0, 0, 0, 0};
            for (int row = 0; row < nb * 8; ++row) {
                const QkvRow m = qkv_row_map(row, d.q, d.r, d.kv);
                if (row < qrg_n + 2 * d.kv + d.ns) ++per_seg[m.seg];
                // the shipped k_bf16_gemv1_qkvrg output rule, row by row
                if (row < d.q) CHECK(m.seg == kSegQ && m.idx == row);
                else if (row < d.q + d.r) CHECK(m.seg == kSegR && m.idx == row - d.q);
                else if (row < 2 * d.q + d.r) CHECK(m.seg == kSegG && m.idx == row - d.q - d.r);
                else if (row < qrg_n + d.kv) CHECK(m.seg == kSegK && m.idx == row - qrg_n);
                else if (row < qrg_n + 2 * d.kv) CHECK(m.seg == kSegV && m.idx == row - qrg_n - d.kv);
                else CHECK(m.seg == kSegSink && m.idx == row - qrg_n - 2 * d.kv);
            }
            CHECK(per_seg[kSegQ] == d.q && per_seg[kSegR] == d.r && per_seg[kSegG] == d.q && per_seg[kSegK] == d.kv && per_seg[kSegV] == d.kv && per_seg[kSegSink] == d.ns);
            // a block never mixes two activations: the 8 rows of a block share the selector of its first row
            for (int b = 0; b < nb; ++b) {
                const int sel = qkv_block_input(b, d.q, d.r, d.kv);
                for (int w = 0; w < 8; ++w) {
                    const int row = b * 8 + w;
                    if (row >= qrg_n + 2 * d.kv + d.ns) break;
                    const QkvRow m = qkv_row_map(row, d.q, d.r, d.kv);
                    const int want = m.seg == kSegK ? 1 : (m.seg == kSegV ? 2 : 0);   // sink rows read the Q input
                    CHECK(want == sel);
                }
            }
        }
        CHECK(!qkv_layout_ok(3072, 4, 1024)); CHECK(!qkv_layout_ok(3072, 384, 1020)); CHECK(!qkv_layout_ok(3070, 384, 1024));
    }

    {   // router fusion: the thread layout of the register-resident normalised input (i = tid + 256 * it, it = 0..3) is the loop order of
        // k_f32_gemv_hiocc (for (i = tid; i < k4; i += 256)) for every D the fused kernel accepts (D % 4 == 0, D <= 4096)
        int dims_checked = 0;
        for (int D = 4; D <= 4096; D += 4) {
            const int d4 = D >> 2;
            for (int tid = 0; tid < 256; ++tid) {
                std::vector<int> loop, regs;
                for (int i = tid; i < d4; i += 256) loop.push_back(i);
                for (int it = 0; it < 4; ++it) { const int i = tid + it * 256; if (i < d4) regs.push_back(i); }
                CHECK(loop == regs);
            }
            ++dims_checked;
        }
        CHECK(dims_checked == 1024);
        // one element past the 4 register slots would be silently dropped: D = 4100 (d4 = 1025) is outside the accepted range
        CHECK(((4100 >> 2) - 1) / 256 >= 4);
    }

    {   // last-block ticket protocol: every arrival order gives exactly one last block (ticket n - 1), which sees all n partials, and the counter ends at 0
        std::mt19937 rng(7);
        const int ns[] = {4, 128};
        for (int n : ns) {
            for (int rep = 0; rep < 200; ++rep) {
                std::vector<int> order(n); for (int i = 0; i < n; ++i) order[i] = i;
                std::shuffle(order.begin(), order.end(), rng);
                int counter = 0, lasts = 0, published = 0;
                bool saw_all = false;
                for (int blk : order) {
                    (void) blk;
                    ++published;                        // the block's partial is stored (and fenced) before its ticket
                    const int t = counter++;            // atomicAdd returns the old value
                    if (fuse_is_last(t, n)) { ++lasts; counter = 0; saw_all = (published == n); }
                }
                CHECK(lasts == 1 && saw_all && counter == 0);
            }
        }
        CHECK(fuse_attn_ticket(0, 0, 24) == 0 && fuse_attn_ticket(63, 23, 24) == 63 * 24 + 23);
        CHECK(fuse_router_ticket(0, 24) == kFuseMaxRows * 24 && fuse_router_ticket(kFuseMaxRows - 1, 24) == fuse_ticket_count(24) - 1);
        CHECK(fuse_attn_ticket(kFuseMaxRows - 1, 23, 24) < fuse_router_ticket(0, 24));   // the two families never share a counter
    }

    {   // ink-r2 bit 32: the MoE-tail tickets never collide with the attention / router tickets, and one counter per (row, 8-column tile)
        const int D = 2304, nt = D / 8;
        CHECK(fuse_moe_tail_ok(1, D, 8) && fuse_moe_tail_ok(12, D, 8) && !fuse_moe_tail_ok(13, D, 8) && !fuse_moe_tail_ok(0, D, 8));
        CHECK(!fuse_moe_tail_ok(1, 2300, 8) && !fuse_moe_tail_ok(1, 4104, 8) && !fuse_moe_tail_ok(1, D, 9) && !fuse_moe_tail_ok(1, D, 0));
        CHECK(nt <= kFuseMoeTiles && fuse_moe_ticket(24, 0, 0) == fuse_ticket_count(24));
        CHECK(fuse_moe_ticket(24, 11, nt - 1) < fuse_ticket_total(24) && fuse_moe_ticket(24, kFuseMoeRows - 1, kFuseMoeTiles - 1) == fuse_ticket_total(24) - 1);
        std::vector<int> seen(fuse_ticket_total(24), 0);
        for (int m = 0; m < kFuseMaxRows; ++m) for (int h = 0; h < 24; ++h) ++seen[fuse_attn_ticket(m, h, 24)];
        for (int m = 0; m < kFuseMaxRows; ++m) ++seen[fuse_router_ticket(m, 24)];
        for (int b = 0; b < 12; ++b) for (int t2 = 0; t2 < nt; ++t2) ++seen[fuse_moe_ticket(24, b, t2)];
        for (int c : seen) CHECK(c <= 1);
        // the last of the top_k = 8 arrivals (in every arrival order) is the one that sees ticket 7, exactly one per tile
        for (int order = 0; order < 50; ++order) {
            int cnt = 0, lasts = 0;
            for (int a = 0; a < 8; ++a) { if (fuse_is_last(cnt++, 8)) ++lasts; }
            CHECK(lasts == 1 && cnt == 8);
        }
        // the fused tile covers the unfused reduce grid ((D + 255) / 256 blocks of 256 threads, one thread per d) column for column
        std::vector<int> cov(D, 0);
        for (int tile = 0; tile < nt; ++tile) for (int j = 0; j < 8; ++j) ++cov[tile * 8 + j];
        for (int d = 0; d < D; ++d) CHECK(cov[d] == 1);
    }

    {   // ink-r2 route trace text format
        CHECK(!route_trace_on(nullptr) && !route_trace_on("") && route_trace_on("t.txt"));
        CHECK(route_trace_index(0, 0, 48, 0) == 0 && route_trace_index(0, 1, 48, 0) == 8 && route_trace_index(1, 0, 48, 0) == 48 * 8);
        const int vl[3] = {0, 6, 7};
        CHECK(route_trace_header(3, 8, 128, vl) == "# ink-route-trace v1 n_visits=3 top_k=8 n_experts=128 visit_layer=0,6,7\n");
        std::vector<int16_t> ids(2 * 3 * 8, -1);
        for (int v = 0; v < 3; ++v) for (int k = 0; k < 8; ++k) ids[route_trace_index(1, v, 3, k)] = static_cast<int16_t>(v * 10 + k);
        const std::string ln = route_trace_line(7, "win", 2, 1, 100, 5, ids.data(), 3, 8);
        CHECK(ln == "R 7 win 2 1 100 5 0,1,2,3,4,5,6,7|10,11,12,13,14,15,16,17|20,21,22,23,24,25,26,27\n");
        const std::string l0 = route_trace_line(8, "win", 2, 0, 99, 4, ids.data(), 3, 8);
        CHECK(l0.find("-1,-1") != std::string::npos);
    }

    {   // fused ShortConv: the K / V head blocks (h, tid < head_dim) cover the kv_dim channels exactly once, and head = c / (C / n_heads) = h
        const int n_kv = 8, head_dim = 128, C = n_kv * head_dim;
        std::vector<int> hits(C, 0);
        for (int h = 0; h < n_kv; ++h)
            for (int tid = 0; tid < 128; ++tid) {
                if (tid >= head_dim) continue;
                const int c = h * head_dim + tid;
                ++hits[c];
                CHECK(c / (C / n_kv) == h);
            }
        for (int c = 0; c < C; ++c) CHECK(hits[c] == 1);
    }

    {   // k / v rows: the shipped k_bf16_gemv1_lds adds `bias ? bias[row] : 0.0f`, which turns -0.0 into +0.0; the fused kernel keeps that add
        volatile float nz = -0.0f, pz = 0.0f;
        const float r = nz + pz;
        unsigned u; std::memcpy(&u, &r, 4);
        CHECK(u == 0u);                                  // +0.0, not -0.0: the add is observable, so the kernel must keep it
        volatile float x = 1.5f;
        const float s = x + pz; CHECK(s == 1.5f);
    }

    test_fast_bits();
    std::printf("ink_hip_port1_test: %s (%d split cases; worst rel err vs double: n=4 %.2e, 8 %.2e, 16 %.2e, 32 %.2e)\n", failed ? "FAILED" : "ok", cases, worst4, worst8, worst16, worst32);
    return failed ? 1 : 0;
}
