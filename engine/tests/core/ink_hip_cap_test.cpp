// engine/tests/core/ink_hip_cap_test.cpp - the pure logic of the ink-cap HIP switches (no GPU, no HIP).
//  - STRATA_INK_VERIFY_ECAP: parsing, the drop rule (row 0 never touched, the cap per draft row, a read expert is never dropped, cap 0, ids outside the range),
//    the union it leaves, monotonicity in the cap, and the uniform-routing union model against a Monte Carlo of the same rule.
//  - split-KV geometry of STRATA_INK_GQA_SHARED: every key of the prefix in exactly one split, whole 64-token pages, the split count a function of the length.
//  - a host model of the shared-K/V split attention: the merge of the splits (fixed order) agrees with the double-precision softmax; one K/V read serves several queries.
//  - STRATA_INK_DF2_KV_COST: off = the shipped window model, the term grows with position and rows, a longer context never picks a bigger window.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_cap.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::inkling2::cap;

namespace {
int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

// k distinct experts per row, drawn like a router would (uniform, without replacement), rank order = draw order.
void draw_rows(std::mt19937& g, int M, int k, std::vector<int32_t>& ids) {
    ids.assign(static_cast<size_t>(M) * k, 0);
    for (int t = 0; t < M; ++t) {
        std::vector<int> pool(kExperts);
        for (int e = 0; e < kExperts; ++e) pool[e] = e;
        for (int j = 0; j < k; ++j) {
            std::uniform_int_distribution<int> d(j, kExperts - 1);
            const int x = d(g);
            std::swap(pool[j], pool[x]);
            ids[static_cast<size_t>(t) * k + j] = pool[j];
        }
    }
}

int count_read(const bool* rd) { int n = 0; for (int e = 0; e < kExperts; ++e) n += rd[e]; return n; }

void test_parse() {
    CHECK(verify_ecap_parse(nullptr) == -1);
    CHECK(verify_ecap_parse("") == -1);
    CHECK(verify_ecap_parse("0") == 0);
    CHECK(verify_ecap_parse("3") == 3);
    CHECK(verify_ecap_parse("7") == 7);
    CHECK(verify_ecap_parse("8") == -2);       // a row names 8 experts: nothing is ever capped
    CHECK(verify_ecap_parse("-1") == -2);
    CHECK(verify_ecap_parse("2x") == -2);
    CHECK(verify_ecap_parse("abc") == -2);
    CHECK(verify_ecap_parse(" 2") == -2);
    CHECK(parse_range(nullptr, 4, 32, 16) == 16);
    CHECK(parse_range("", 4, 32, 16) == 16);
    CHECK(parse_range("8", 4, 32, 16) == 8);
    CHECK(parse_range("3", 4, 32, 16) == 16);
    CHECK(parse_range("33", 4, 32, 16) == 16);
    CHECK(parse_range("-8", 4, 32, 16) == 16);
    CHECK(parse_range("8x", 4, 32, 16) == 16);
    CHECK(flag_on("1") && !flag_on("0") && !flag_on("") && !flag_on(nullptr) && !flag_on("11") && !flag_on("true"));
    CHECK(kv_cost_parse(nullptr) == 0.0 && kv_cost_parse("") == 0.0 && kv_cost_parse("0") == 0.0 && kv_cost_parse("-1") == 0.0 && kv_cost_parse("x") == 0.0);
    CHECK(kv_cost_parse("0.5") == 0.5 && kv_cost_parse("2") == 2.0 && kv_cost_parse("1000") == 0.0);
}

void test_drop_rule() {
    std::mt19937 g(7);
    std::vector<int32_t> ids;
    for (int M = 2; M <= kMaxRows; ++M) {
        for (int rep = 0; rep < 40; ++rep) {
            draw_rows(g, M, kTopK, ids);
            bool drop[kMaxRows * kTopK], rd[kExperts];
            // row 0 is never touched, whatever the cap
            for (int cap = 0; cap < kTopK; ++cap) {
                const int dropped = verify_ecap_drop(ids.data(), M, kTopK, cap, drop, rd);
                for (int j = 0; j < kTopK; ++j) CHECK(!drop[j]);
                int nd = 0;
                for (int i = 0; i < M * kTopK; ++i) nd += drop[i];
                CHECK(nd == dropped);
                // each draft row adds at most `cap` experts nobody read before it; entries of a read expert are never dropped
                bool seen[kExperts] = {};
                for (int j = 0; j < kTopK; ++j) seen[ids[j]] = true;
                for (int t = 1; t < M; ++t) {
                    int added = 0;
                    for (int j = 0; j < kTopK; ++j) {
                        const int i = t * kTopK + j;
                        const int e = ids[i];
                        if (seen[e]) { CHECK(!drop[i]); continue; }
                        if (!drop[i]) { ++added; seen[e] = true; } else { CHECK(added >= cap); }
                    }
                    CHECK(added <= cap);
                }
                // the union read equals the union of the kept entries, and never exceeds 8 + cap * (M - 1)
                bool kept[kExperts] = {};
                for (int i = 0; i < M * kTopK; ++i) if (!drop[i]) kept[ids[i]] = true;
                CHECK(count_read(rd) == count_read(kept));
                CHECK(count_read(rd) <= kTopK + cap * (M - 1));
            }
            // cap 0: the window reads row 0's experts only
            const int d0 = verify_ecap_drop(ids.data(), M, kTopK, 0, drop, rd);
            (void)d0;
            CHECK(count_read(rd) == kTopK);
            // more cap never reads fewer experts and never drops more
            int prev_union = 0, prev_drop = 1 << 30;
            for (int cap = 0; cap < kTopK; ++cap) {
                const int dd = verify_ecap_drop(ids.data(), M, kTopK, cap, drop, rd);
                const int u = count_read(rd);
                CHECK(u >= prev_union);
                CHECK(dd <= prev_drop);
                prev_union = u; prev_drop = dd;
            }
            // cap >= k: nothing dropped (the whole union is read)
            CHECK(verify_ecap_drop(ids.data(), M, kTopK, kTopK, drop, rd) == 0);
            // cap < 0 (off): nothing dropped
            CHECK(verify_ecap_drop(ids.data(), M, kTopK, -1, drop, rd) == 0);
        }
    }
    // hand case: row 0 {0..7}, row 1 {0,1,100,101,102,103,104,105}, cap 2: keeps 0,1 (read), 100, 101; drops 102..105
    const int32_t h[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 100, 101, 102, 103, 104, 105};
    bool drop[16], rd[kExperts];
    CHECK(verify_ecap_drop(h, 2, 8, 2, drop, rd) == 4);
    CHECK(!drop[8] && !drop[9] && !drop[10] && !drop[11] && drop[12] && drop[13] && drop[14] && drop[15]);
    CHECK(count_read(rd) == 10);
    // ids outside 0..127 (a tail-skipped entry) are left alone and cost nothing
    const int32_t o[16] = {0, 1, 2, 3, 4, 5, 6, 7, -1, 1, 100, 200, 102, 103, 104, 105};
    CHECK(verify_ecap_drop(o, 2, 8, 1, drop, rd) == 4);
    CHECK(!drop[8] && !drop[11] && !drop[10] && drop[12]);
    // M = 1: nothing to cap
    CHECK(verify_ecap_drop(h, 1, 8, 0, drop, rd) == 0);
}

// The device kernel's arithmetic on (ids, w): the dropped entry gets row 0's rank-0 id and the weight 0.  Same rule in plain C++, compared to the reference.
void test_kernel_mirror() {
    std::mt19937 g(11);
    std::vector<int32_t> ids;
    for (int rep = 0; rep < 200; ++rep) {
        const int M = 2 + rep % 11, cap = rep % kTopK;
        draw_rows(g, M, kTopK, ids);
        std::vector<float> w(ids.size(), 0.125f);
        std::vector<int32_t> dev = ids;
        std::vector<float> dw = w;
        // kernel loop
        bool rd[kExperts] = {};
        const int32_t keep = dev[0];
        for (int j = 0; j < kTopK; ++j) rd[dev[j]] = true;
        for (int t = 1; t < M; ++t) {
            int added = 0;
            for (int j = 0; j < kTopK; ++j) {
                const int i = t * kTopK + j;
                const int e = dev[i];
                if (e < 0 || e >= kExperts || rd[e]) continue;
                if (added < cap) { rd[e] = true; ++added; } else { dev[i] = keep; dw[i] = 0.0f; }
            }
        }
        bool drop[kMaxRows * kTopK], rr[kExperts];
        verify_ecap_drop(ids.data(), M, kTopK, cap, drop, rr);
        for (int i = 0; i < M * kTopK; ++i) {
            CHECK(drop[i] == (dw[i] == 0.0f));
            CHECK(drop[i] ? dev[i] == keep : dev[i] == ids[i]);
        }
        // the grouped path reads the distinct ids of dev: exactly the union of the rule
        bool u[kExperts] = {};
        for (int i = 0; i < M * kTopK; ++i) u[dev[i]] = true;
        CHECK(count_read(u) == count_read(rr));
    }
}

void test_union_model() {
    CHECK(std::fabs(expected_union(1) - 8.0) < 1e-9);
    CHECK(std::fabs(expected_union(2) - 15.5) < 1e-9);   // 128 * (1 - (15/16)^2) = 15.5
    double prev = 0.0;
    for (int M = 1; M <= kMaxRows; ++M) { const double u = expected_union(M); CHECK(u > prev && u <= kExperts); prev = u; }
    // Monte Carlo of the drawing used above agrees with the formula (loose: 2%)
    std::mt19937 g(3);
    std::vector<int32_t> ids;
    for (int M : {2, 5, 8, 12}) {
        double sum = 0.0;
        const int N = 4000;
        for (int r = 0; r < N; ++r) {
            draw_rows(g, M, kTopK, ids);
            bool u[kExperts] = {};
            for (int32_t e : ids) u[e] = true;
            sum += count_read(u);
        }
        CHECK(std::fabs(sum / N - expected_union(M)) < 0.02 * expected_union(M));
    }
    // bytes: grouped path = union, direct path = rows x k (no dedupe), both x 48 visits
    const double eb = 2.8e6;
    CHECK(std::fabs(window_expert_bytes(1, eb, true) - 48 * 8 * eb) < 1.0);
    CHECK(window_expert_bytes(8, eb, false) == 48.0 * 64 * eb);
    CHECK(window_expert_bytes(8, eb, true) < window_expert_bytes(8, eb, false));
}

void test_geometry() {
    CHECK(gqa_n_eff(0, 16, 256) == 1);
    CHECK(gqa_n_eff(1, 16, 256) == 1);
    CHECK(gqa_n_eff(256, 16, 256) == 1);
    CHECK(gqa_n_eff(257, 16, 256) == 2);
    CHECK(gqa_n_eff(4096, 16, 256) == 16);
    CHECK(gqa_n_eff(1000000, 16, 256) == 16);
    CHECK(gqa_n_eff(1000000, 32, 256) == 32);
    for (int len : {0, 1, 63, 64, 65, 255, 256, 257, 1000, 4096, 29500, 118000}) {
        for (int n_cfg : {4, 8, 16, 32}) {
            for (int chunk : {64, 256, 1024}) {
                const int n = gqa_n_eff(len, n_cfg, chunk);
                CHECK(n >= 1 && n <= n_cfg);
                std::vector<int> hit(static_cast<size_t>(len), 0);
                int prev_end = 0;
                for (int sp = 0; sp < n; ++sp) {
                    const KeyRange r = gqa_split_range(len, n, sp);
                    CHECK(r.beg >= prev_end || r.beg == r.end);       // ranges are ordered and disjoint
                    CHECK(r.beg % 64 == 0 || r.beg == len);           // whole pages
                    for (int k = r.beg; k < r.end; ++k) ++hit[k];
                    if (r.end > r.beg) prev_end = r.end;
                }
                for (int k = 0; k < len; ++k) CHECK(hit[k] == 1);
                CHECK(gqa_split_chunk(len, n) % 64 == 0);
            }
        }
    }
}

// Host model of k3_gqa_shared_part + _reduce for ONE query: per wave online softmax over kp = beg + wave, step 8; 8-wave merge in order; merge of the splits in
// order; optional tree partial last; sink counted once (split 0, wave 0).  Compared with the double-precision softmax.
struct Part { float o, gmax, s; };
Part wave_merge(const std::vector<float>& sc, const std::vector<float>& val, int beg, int end, bool sink0, float sink) {
    float wmax[8], wsum[8], wo[8];
    for (int w = 0; w < 8; ++w) {
        float ml = (w == 0 && sink0) ? sink : -1e30f, se = (w == 0 && sink0) ? 1.0f : 0.0f, o = 0.0f;
        for (int kp = beg + w; kp < end; kp += 8) {
            const float nm = std::max(ml, sc[kp]);
            const float al = std::exp(ml - nm), be = std::exp(sc[kp] - nm);
            o = std::fma(o, al, be * val[kp]);
            se = std::fma(se, al, be);
            ml = nm;
        }
        wmax[w] = ml; wsum[w] = se; wo[w] = o;
    }
    float gmax = -1e30f;
    for (int w = 0; w < 8; ++w) gmax = std::max(gmax, wmax[w]);
    float tot = 0.0f, r = 0.0f;
    for (int w = 0; w < 8; ++w)
        if (wsum[w] > 0.0f) { const float wt = std::exp(wmax[w] - gmax); tot += wt * wsum[w]; r = std::fma(wt, wo[w], r); }
    return Part{r, gmax, tot};
}

float shared_attention(const std::vector<float>& sc, const std::vector<float>& val, int len, int n_cfg, int chunk, bool has_sink, float sink) {
    const int n = gqa_n_eff(len, n_cfg, chunk);
    std::vector<Part> parts;
    for (int sp = 0; sp < n; ++sp) {
        const KeyRange r = gqa_split_range(len, n, sp);
        parts.push_back(wave_merge(sc, val, r.beg, r.end, sp == 0 && has_sink, sink));
    }
    float gmax = -1e30f;
    for (const Part& p : parts) gmax = std::max(gmax, p.gmax);
    float tot = 0.0f, r = 0.0f;
    for (const Part& p : parts)
        if (p.s > 0.0f) { const float wt = std::exp(p.gmax - gmax); tot += wt * p.s; r = std::fma(wt, p.o, r); }
    return r / std::max(tot, 1e-30f);
}

double ref_attention(const std::vector<float>& sc, const std::vector<float>& val, int len, bool has_sink, float sink) {
    double m = has_sink ? sink : -1e300;
    for (int k = 0; k < len; ++k) m = std::max<double>(m, sc[k]);
    double tot = has_sink ? std::exp(static_cast<double>(sink) - m) : 0.0, acc = 0.0;
    for (int k = 0; k < len; ++k) { const double e = std::exp(static_cast<double>(sc[k]) - m); tot += e; acc += e * val[k]; }
    return acc / tot;
}

void test_shared_attention_model() {
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (int len : {1, 7, 64, 300, 1025, 4096, 20000}) {
        for (bool sink : {false, true}) {
            std::vector<float> sc(len), val(len);
            for (int k = 0; k < len; ++k) { sc[k] = nd(g); val[k] = nd(g); }
            const double ref = ref_attention(sc, val, len, sink, 0.5f);
            for (int n_cfg : {4, 16, 32}) {
                const float a = shared_attention(sc, val, len, n_cfg, 256, sink, 0.5f);
                const float b = shared_attention(sc, val, len, n_cfg, 256, sink, 0.5f);
                CHECK(std::memcmp(&a, &b, 4) == 0);                    // deterministic
                CHECK(std::fabs(a - ref) <= 2e-5 * std::max(1.0, std::fabs(ref)));
            }
        }
    }
}

void test_window_cost() {
    // pref_p: expected tokens of a chain of prefixes, a plausible confident drafter
    double pref[9];
    pref[0] = 1.0;
    double cum = 1.0;
    for (int i = 0; i < 7; ++i) { cum *= 0.8; pref[i + 1] = pref[i] + cum; }
    CHECK(kv_cost_term(5, 30000, 0.0, false) == 0.0);                  // off: no term
    CHECK(kv_cost_term(5, 0, 0.5, false) == 0.0);
    CHECK(kv_cost_term(1, 32768, 0.5, false) == 0.5);
    CHECK(kv_cost_term(5, 65536, 0.5, false) > kv_cost_term(5, 32768, 0.5, false));
    CHECK(kv_cost_term(8, 32768, 0.5, false) > kv_cost_term(4, 32768, 0.5, false));
    CHECK(kv_cost_term(8, 32768, 0.5, true) < kv_cost_term(8, 32768, 0.5, false));
    // off = the shipped choice for every position (the model without the term)
    for (int pos : {100, 8000, 32000, 118000}) {
        const int shipped = pick_window(pref, 8, 3, 4.2, 1.0, pos, 0.0, false);
        CHECK(shipped == pick_window(pref, 8, 3, 4.2, 1.0, 0, 0.0, false));
    }
    // a deeper context never picks a bigger window
    int prev = 99;
    for (int pos : {0, 4096, 16384, 32768, 65536, 118000}) {
        const int m = pick_window(pref, 8, 3, 4.2, 1.0, pos, 0.54, false);
        CHECK(m <= prev);
        prev = m;
    }
    // with the unshared tree kernel a 118K context needs a smaller window than none at all; the shared kernel (smaller row slope) keeps a bigger one
    CHECK(pick_window(pref, 8, 3, 4.2, 1.0, 118000, 0.54, false) <= pick_window(pref, 8, 3, 4.2, 1.0, 118000, 0.54, true));
    CHECK(pick_window(pref, 8, 3, 4.2, 1.0, 118000, 0.54, true) <= pick_window(pref, 8, 3, 4.2, 1.0, 0, 0.0, false));
}
}  // namespace

int main() {
    test_parse();
    test_drop_rule();
    test_kernel_mirror();
    test_union_model();
    test_geometry();
    test_shared_attention_model();
    test_window_cost();
    if (failed) { std::fprintf(stderr, "ink_hip_cap_test: %d FAILED\n", failed); return 1; }
    std::printf("ink_hip_cap_test: ok\n");
    return 0;
}
