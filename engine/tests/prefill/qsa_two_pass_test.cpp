// tests/prefill/qsa_two_pass_test.cpp - STRATA_SELECT_TWO_PASS without a GPU (qsa_two_pass.hpp).
//
// 1. TF32: the host copy of cvt.rna.tf32.f32 rounds to nearest, ties away from zero.
// 2. The bound: for random and adversarial indexer queries and keys, the single-pass score S1 and the 3xTF32 score S3
//    are computed from the same TF32 operands as the kernels, with each MMA modelled two ways - exact then rounded to
//    nearest (the most accurate hardware), and aligned to the largest addend with every addend and the result
//    truncated to 24 bits (no guard bits, the least accurate model) - and |S1 - S3| must stay within eps.  The exact
//    cross term |qh.kl + ql.kh| must stay within its Cauchy-Schwarz part.
// 3. The cut-off rule: rows of 3xTF32 scores, single-pass scores anywhere inside [S3 - eps, S3 + eps] (pushed across
//    the threshold where possible), ties at the threshold, every tail weight, short and long rows (the sampled
//    candidate threshold), the identity: a host copy of the band kernel picks the blocks to score again, and the
//    top-k of the resulting row (block_topk_kernel's rule) must be the top-k of the 3xTF32 row, id for id.
// Exits non-zero on the first failure.  No GPU, no model.
#include "strata/kernels/qsa_two_pass.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace tp = strata::kernels::two_pass;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);       \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            ++g_fail;                                                       \
            if (g_fail > 20) std::exit(1);                                  \
        }                                                                   \
    } while (0)

float up(double x) {   // the smallest float >= x (x finite and in range)
    float f = (float) x;
    if ((double) f < x) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return f;
}
float down(double x) {
    float f = (float) x;
    if ((double) f > x) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    return f;
}

// Shewchuk's exact summation (Python's math.fsum): the sum of doubles, correctly rounded
double fsum(const std::vector<double>& xs) {
    std::vector<double> p;
    for (double x : xs) {
        size_t i = 0;
        for (double y : p) {
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            const double hi = x + y, lo = y - (hi - x);
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        p.resize(i);
        p.push_back(x);
    }
    double s = 0.0;
    for (size_t i = p.size(); i-- > 0;) s += p[i];   // the partials are non-overlapping: this is the rounded sum
    return s;
}

// ---- 1. TF32
void test_tf32() {
    auto bits = [](float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; };
    CHECK(tp::tf32_rna_host(1.0f) == 1.0f, "1.0");
    CHECK(tp::tf32_rna_host(1.0f + 0x1p-11f) == 1.0f + 0x1p-10f, "a tie rounds away from zero");
    CHECK(tp::tf32_rna_host(-(1.0f + 0x1p-11f)) == -(1.0f + 0x1p-10f), "a negative tie rounds away from zero");
    CHECK(tp::tf32_rna_host(1.0f + 0x1p-12f) == 1.0f, "below the tie rounds down");
    CHECK((bits(tp::tf32_rna_host(3.14159265f)) & 0x1fffu) == 0u, "the low 13 bits are zero");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (int i = 0; i < 100000; ++i) {
        const float x = nd(rng) * std::ldexp(1.0f, (int) (rng() % 40) - 20);
        const float h = tp::tf32_rna_host(x);
        CHECK(std::fabs((double) x - (double) h) <= std::ldexp(std::fabs((double) x), -11), "TF32 error %g", (double) x);
    }
}

// ---- 2. the bound
struct Op { float h, l; };   // tf32(x), tf32(x - tf32(x)): the kernels' split
Op split(float x) {
    const float h = tp::tf32_rna_host(x);
    return {h, tp::tf32_rna_host(x - h)};
}

// one MMA: the accumulator c plus 8 exact products
float mma_rn(float c, const double* p) {
    std::vector<double> t(p, p + 8);
    t.push_back(c);
    return (float) fsum(t);
}
float trunc_to(double v, int e) {   // toward zero to a multiple of 2^e
    const double q = std::ldexp(1.0, e);
    return (float) (std::trunc(v / q) * q);
}
float mma_trunc(float c, const double* p) {
    double t[9];
    for (int i = 0; i < 8; ++i) t[i] = p[i];
    t[8] = c;
    int emax = std::numeric_limits<int>::min();
    for (double v : t)
        if (v != 0.0) { int e; std::frexp(v, &e); emax = std::max(emax, e); }
    if (emax == std::numeric_limits<int>::min()) return 0.0f;
    std::vector<double> a;
    for (double v : t) {   // every addend kept to 24 bits below the largest one's leading bit, toward zero
        const double q = std::ldexp(1.0, emax - 24);
        a.push_back(std::trunc(v / q) * q);
    }
    const double s = fsum(a);
    if (s == 0.0) return 0.0f;
    int e;
    std::frexp(s, &e);
    return trunc_to(s, e - 24);   // the result truncated to FP32's 24 bits
}

struct Pair { std::vector<float> q, k; };   // q: 4 heads x 128, k: 128

// The scores the kernels compute, per model: S1 (qh*kh, 16 MMAs per head) and S3 (ql*kh, qh*kl, qh*kh per step).
void scores(const Pair& x, bool trunc, float& s1, float& s3, double cross[4], double hn[4][2], double kn[2]) {
    std::vector<Op> k(128);
    for (int i = 0; i < 128; ++i) k[i] = split(x.k[i]);
    double kh2 = 0, kl2 = 0;
    for (int i = 0; i < 128; ++i) { kh2 += (double) k[i].h * k[i].h; kl2 += (double) k[i].l * k[i].l; }
    kn[0] = std::sqrt(kh2);
    kn[1] = std::sqrt(kl2);
    s1 = s3 = 0.0f;
    for (int h = 0; h < 4; ++h) {
        std::vector<Op> q(128);
        for (int i = 0; i < 128; ++i) q[i] = split(x.q[h * 128 + i]);
        double qh2 = 0, ql2 = 0;
        for (int i = 0; i < 128; ++i) { qh2 += (double) q[i].h * q[i].h; ql2 += (double) q[i].l * q[i].l; }
        hn[h][0] = std::sqrt(qh2);
        hn[h][1] = std::sqrt(ql2);
        std::vector<double> d;
        for (int i = 0; i < 128; ++i) { d.push_back((double) q[i].h * k[i].l); d.push_back((double) q[i].l * k[i].h); }
        cross[h] = fsum(d);
        float c1 = 0.0f, c3 = 0.0f;
        for (int st = 0; st < 16; ++st) {
            double p_hh[8], p_lh[8], p_hl[8];
            for (int j = 0; j < 8; ++j) {
                const int i = 8 * st + j;
                p_hh[j] = (double) q[i].h * k[i].h;
                p_lh[j] = (double) q[i].l * k[i].h;
                p_hl[j] = (double) q[i].h * k[i].l;
            }
            c1 = trunc ? mma_trunc(c1, p_hh) : mma_rn(c1, p_hh);
            c3 = trunc ? mma_trunc(c3, p_lh) : mma_rn(c3, p_lh);   // the kernel's order: al*bh, ah*bl, ah*bh
            c3 = trunc ? mma_trunc(c3, p_hl) : mma_rn(c3, p_hl);
            c3 = trunc ? mma_trunc(c3, p_hh) : mma_rn(c3, p_hh);
        }
        s1 += c1 > 0.0f ? c1 : 0.0f;
        s3 += c3 > 0.0f ? c3 : 0.0f;
    }
}

// eps as the band kernel forms it (norms rounded up, the coefficients and eps rounded up)
float eps_of(const double hn[4][2], const double kn[2]) {
    double a = 0, c = 0;
    for (int h = 0; h < 4; ++h) { a += hn[h][0]; c += hn[h][1]; }
    a = up(a) * (1 + 1e-12);
    c = up(c) * (1 + 1e-12);
    double P, Q;
    tp::coefficients(a, c, P, Q);
    const float Pf = up(P), Qf = up(Q), kh = up(kn[0] * (1 + 1e-12)), kl = up(kn[1] * (1 + 1e-12));
    return up((double) Pf * kl + (double) Qf * kh + (double) tp::kAbs);
}

void test_bound() {
    std::mt19937 rng(20261024);
    std::normal_distribution<float> nd;
    std::uniform_int_distribution<int> small(-3, 3), expo(-12, 12), coin(0, 9);
    // the worst rounding: mantissas just below a TF32 tie, so |x - tf32(x)| is nearly 2^-11 |x|
    auto worst = [&](float sign) {
        uint32_t b = 0x3f800000u | ((rng() & 0x3ffu) << 13) | 0x0fffu;   // ...0 1111 1111 1111 in the dropped bits
        float f;
        std::memcpy(&f, &b, 4);
        return sign * std::ldexp(f, expo(rng) / 4);
    };
    const char* names[] = {"normal", "wide magnitudes and zeros", "small integers", "aligned worst rounding (q = k)",
                           "worst rounding, signs of k"};
    for (int mode = 0; mode < 5; ++mode) {
        double worst_ratio[2] = {0, 0}, worst_cross = 0;
        const int N = mode >= 3 ? 1500 : 3000;
        for (int n = 0; n < N; ++n) {
            Pair x;
            x.q.resize(512);
            x.k.resize(128);
            for (int i = 0; i < 128; ++i) {
                float v;
                if (mode == 0) v = nd(rng);
                else if (mode == 1) v = coin(rng) == 0 ? 0.0f : std::ldexp(nd(rng), expo(rng));
                else if (mode == 2) v = (float) small(rng);
                else v = worst(nd(rng) > 0 ? 1.0f : -1.0f);
                x.k[i] = v;
            }
            for (int h = 0; h < 4; ++h)
                for (int i = 0; i < 128; ++i) {
                    float v;
                    if (mode == 0) v = nd(rng);
                    else if (mode == 1) v = coin(rng) == 0 ? 0.0f : std::ldexp(nd(rng), expo(rng));
                    else if (mode == 2) v = (float) small(rng);
                    else if (mode == 3) v = x.k[i];   // every head aligned with k, lo parts too: Cauchy-Schwarz is tight
                    else v = worst(x.k[i] > 0 ? 1.0f : -1.0f);   // independent worst roundings, positive dot products
                    x.q[h * 128 + i] = v;
                }
            for (int model = 0; model < 2; ++model) {
                float s1, s3;
                double cross[4], hn[4][2], kn[2];
                scores(x, model == 1, s1, s3, cross, hn, kn);
                const float e = eps_of(hn, kn);
                const double d = std::fabs((double) s1 - (double) s3);
                CHECK(d <= (double) e, "%s, %s model: |S1 - S3| = %.9g > eps %.9g", names[mode],
                      model ? "truncating" : "rounding", d, (double) e);
                worst_ratio[model] = std::max(worst_ratio[model], d / (double) e);
                if (model == 0)
                    for (int h = 0; h < 4; ++h) {
                        const double cb = hn[h][0] * kn[1] + hn[h][1] * kn[0];
                        CHECK(std::fabs(cross[h]) <= cb * (1 + 1e-12) + 1e-300, "%s: cross term %.9g > %.9g", names[mode],
                              std::fabs(cross[h]), cb);
                        if (cb > 0) worst_cross = std::max(worst_cross, std::fabs(cross[h]) / cb);
                    }
            }
        }
        std::printf("bound, %-36s: largest |S1 - S3| / eps %.4f (rounding MMA), %.4f (truncating MMA); "
                    "cross term / its bound %.4f\n", names[mode], worst_ratio[0], worst_ratio[1], worst_cross);
    }
}

// ---- 3. the cut-off rule
constexpr int R = 4;
uint32_t key(float s) { return tp::order_key_host(s); }

// the largest key k with (sum of weights of entries with key >= k) >= width (block_topk_kernel's threshold)
uint32_t kth(std::vector<std::pair<uint32_t, int>> kw, int64_t width) {
    std::sort(kw.begin(), kw.end(), [](auto& a, auto& b) { return a.first > b.first; });
    int64_t c = 0;
    for (auto& [k, w] : kw) {
        c += w;
        if (c >= width) return k;
    }
    return 0u;   // fewer cells than the width: the radix scan ends at digit 0 every pass
}

// block_topk_kernel's ids: cells of blocks above the threshold, and the first (width - above) tied cells by index
std::vector<int32_t> topk(const std::vector<float>& sc, int64_t n_kv, int64_t n_bid, int64_t width) {
    std::vector<int32_t> out;
    if (n_kv <= width) {
        for (int64_t j = 0; j < n_kv; ++j) out.push_back((int32_t) j);
        return out;
    }
    auto weight = [&](int64_t b) { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    std::vector<std::pair<uint32_t, int>> kw;
    for (int64_t b = 0; b <= n_bid; ++b)
        if (weight(b)) kw.push_back({key(sc[b]), weight(b)});
    const uint32_t thr = kth(kw, width);
    int64_t above = 0;
    for (int64_t b = 0; b <= n_bid; ++b)
        if (weight(b) && key(sc[b]) > thr) above += weight(b);
    int64_t eq_left = width - above;
    for (int64_t b = 0; b <= n_bid; ++b) {
        const int w = weight(b);
        if (!w) continue;
        const uint32_t k = key(sc[b]);
        if (k > thr) for (int c = 0; c < w; ++c) out.push_back((int32_t) (b * R + c));
        else if (k == thr) for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out.push_back((int32_t) (b * R + c));
    }
    return out;
}

struct Band { int mode = 0; std::vector<int64_t> again; int64_t cand = 0; };

// the band kernel on the host (tp_band_kernel, qsa_select.cu): the same steps and constants
Band band(const std::vector<float>& s1, const std::vector<float>& eps, int64_t n_kv, int64_t n_bid, int64_t width) {
    Band r;
    if (n_kv <= width) return r;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    auto interval = [&](int64_t b, float& lo, float& hi, float& e) {
        e = eps[b];
        lo = down((double) s1[b] - (double) e);
        hi = up((double) s1[b] + (double) e);
    };
    float F = -std::numeric_limits<float>::infinity();
    if (nb > tp::kCandCap) {
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int64_t ns = (nb + stride - 1) / stride;
        std::vector<std::pair<uint32_t, int>> kw;
        for (int64_t i = 0; i < ns; ++i) {
            const int64_t b = i * stride;
            uint32_t k = 0u;
            if (b < n_bid) { float lo, hi, e; interval(b, lo, hi, e); k = key(lo); }
            else if (w_tail > 0) k = key(s1[b]);
            kw.push_back({k, 1});
        }
        const int64_t ks = 2 * ((width + R * stride - 1) / (R * stride)) + 16;
        const uint32_t fk = kth(kw, std::min(ks, ns));
        if (fk != 0u) F = tp::key_float_host(fk);
    }
    std::vector<int64_t> cand;
    int64_t wf = 0;
    float E = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        float lo, hi, e = 0.0f;
        int w;
        if (b < n_bid) { w = R; interval(b, lo, hi, e); }
        else { w = w_tail; if (!w) continue; lo = hi = s1[b]; }
        if (lo >= F) wf += w;
        if (hi >= F) { cand.push_back(b); E = std::max(E, e); }
    }
    r.cand = (int64_t) cand.size();
    if ((int64_t) cand.size() > tp::kCandCap || wf < width) { r.mode = 2; return r; }
    std::vector<std::pair<uint32_t, int>> kw;
    for (int64_t b : cand) kw.push_back({key(s1[b]), b < n_bid ? R : w_tail});
    const float T1 = tp::key_float_host(kth(kw, width));
    const float lo_b = std::max(down((double) T1 - (double) E), F), hi_b = up((double) T1 + (double) E);
    int res[8] = {};
    for (int64_t b : cand) {
        if (b >= n_bid) continue;
        float lo, hi, e;
        interval(b, lo, hi, e);
        if (hi >= lo_b && lo <= hi_b) { r.again.push_back(b); ++res[b & 7]; }
    }
    for (int x : res) if (x > tp::kResCap) { r.mode = 2; return r; }
    r.mode = 1;
    return r;
}

void test_rule() {
    std::mt19937 rng(424242);
    std::normal_distribution<double> nd;
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const int64_t sizes[] = {300, 512, 600, 1500, 4000, 5119, 5120, 5121, 9000, 20000, 65000};
    const char* kinds[] = {"continuous", "small integers (ties)", "a plateau at the threshold", "eps wide against the spread",
                           "heavy tail", "every score equal"};
    int64_t rows = 0, full = 0, again = 0, cand = 0;
    for (int kind = 0; kind < 6; ++kind) {
        const int64_t rows0 = rows, full0 = full, again0 = again;
        for (int64_t n_bid : sizes) {
            for (int tail = 0; tail < 4; ++tail) {
                for (int rep = 0; rep < (n_bid > 20000 ? 2 : 4); ++rep) {
                    const int64_t n_kv = n_bid * R + tail, width = std::min<int64_t>(n_kv, 2048 + R - 1);
                    std::vector<float> s3((size_t) n_bid + 1), s1((size_t) n_bid + 1), eps((size_t) n_bid + 1);
                    // kind 0: continuous; 1: small integers (ties); 2: a plateau at the threshold; 3: eps wide
                    // against the spread; 4: heavy tail; 5: every score equal
                    for (int64_t b = 0; b < n_bid; ++b) {
                        double v;
                        if (kind == 1) v = (double) (int) (ud(rng) * 40);
                        else if (kind == 2) v = ud(rng) < 0.3 ? 7.0 : 7.0 + nd(rng);
                        else if (kind == 4) v = std::exp(2.0 * nd(rng));
                        else if (kind == 5) v = 3.0;
                        else v = std::max(0.0, 2.0 + nd(rng));
                        s3[b] = (float) v;
                        const double scale = kind == 3 ? 0.3 : (kind == 1 ? 0.6 : 0.002);
                        eps[b] = (float) (scale * (0.5 + ud(rng)));
                    }
                    s3[n_bid] = tail ? 1e9f + (float) ud(rng) : (float) ud(rng);   // the tail: exact, +1e9 with cells
                    eps[n_bid] = 0.0f;
                    // the 3xTF32 threshold, to push single-pass scores across it
                    const std::vector<int32_t> ref = topk(s3, n_kv, n_bid, width);
                    std::vector<std::pair<uint32_t, int>> kw;
                    for (int64_t b = 0; b <= n_bid; ++b) {
                        const int w = b < n_bid ? R : tail;
                        if (w) kw.push_back({key(s3[b]), w});
                    }
                    const float T = n_kv > width ? tp::key_float_host(kth(kw, width)) : 0.0f;
                    for (int64_t b = 0; b < n_bid; ++b) {
                        // S1 inside [S3 - eps, S3 + eps]: towards and across the threshold where it can, else random
                        const double e = eps[b] * (1.0 - 1e-6);
                        double d;
                        if (rep % 2 == 0) d = (s3[b] >= T ? -e : e);
                        else d = (2.0 * ud(rng) - 1.0) * e;
                        s1[b] = (float) ((double) s3[b] + d);
                        if (std::fabs((double) s1[b] - (double) s3[b]) > eps[b]) s1[b] = s3[b];
                    }
                    s1[n_bid] = s3[n_bid];
                    const Band bd = band(s1, eps, n_kv, n_bid, width);
                    std::vector<float> row = s1;
                    if (bd.mode == 2) row = s3;
                    for (int64_t b : bd.again) row[b] = s3[b];
                    const std::vector<int32_t> got = topk(row, n_kv, n_bid, width);
                    CHECK(got == ref, "kind %d, %lld blocks, tail %d, rep %d: ids differ (mode %d, %zu scored again)", kind,
                          (long long) n_bid, tail, rep, bd.mode, bd.again.size());
                    ++rows;
                    full += bd.mode == 2;
                    again += (int64_t) bd.again.size();
                    cand += bd.cand;
                }
            }
        }
        std::printf("rule, %-28s: %3lld rows, %3lld scored again in full, %.1f blocks scored again per row\n", kinds[kind],
                    (long long) (rows - rows0), (long long) (full - full0),
                    rows > rows0 ? (double) (again - again0) / (double) (rows - rows0) : 0.0);
    }
    std::printf("rule: %lld rows, ids identical in every one; %lld scored again in full (the list or the bound could not "
                "settle them), %.1f blocks scored again and %.0f candidates per row\n", (long long) rows, (long long) full,
                rows ? (double) again / rows : 0.0, rows ? (double) cand / rows : 0.0);
    // the guard bites: keep the single-pass score of one block whose interval reaches the threshold, and the ids move
    {
        const int64_t n_bid = 1000, n_kv = n_bid * R, width = 2048 + R - 1;
        std::vector<float> s3((size_t) n_bid + 1), s1((size_t) n_bid + 1), eps((size_t) n_bid + 1, 0.01f);
        for (int64_t b = 0; b < n_bid; ++b) s3[b] = 1.0f + 0.001f * (float) b;   // distinct, rising
        s3[n_bid] = 0.0f;
        eps[n_bid] = 0.0f;
        const std::vector<int32_t> ref = topk(s3, n_kv, n_bid, width);
        // the 513th block from the top (block 487) sits at the threshold; its single-pass score 0.009 lower
        for (int64_t b = 0; b <= n_bid; ++b) s1[b] = s3[b];
        s1[487] = s3[487] - 0.009f;
        s1[486] = s3[486] + 0.009f;
        const Band bd = band(s1, eps, n_kv, n_bid, width);
        CHECK(bd.mode == 1 && std::find(bd.again.begin(), bd.again.end(), 487) != bd.again.end(),
              "block 487 must be scored again (mode %d)", bd.mode);
        std::vector<float> row = s1;
        for (int64_t b : bd.again) row[b] = s3[b];
        CHECK(topk(row, n_kv, n_bid, width) == ref, "the guarded row must select today's ids");
        CHECK(topk(s1, n_kv, n_bid, width) != ref, "without the re-score the ids must differ (the test bites)");
    }
}

// ---- 4. STRATA_SELECT_F16_FP32_NORM=1: exact IEEE-754 binary32 directed-rounding host model
float f32_from_f64_ru(double s, double err) {
    if (!(s <= 3.4028234663852886e+38)) return std::numeric_limits<float>::infinity();
    float r = (float) s;
    if ((double) r < s || ((double) r == s && err > 0.0)) r = std::nextafter(r, std::numeric_limits<float>::infinity());
    return r;
}
float f32_from_f64_rd(double s, double err) {
    if (!(s >= -3.4028234663852886e+38)) return -std::numeric_limits<float>::infinity();
    float r = (float) s;
    if ((double) r > s || ((double) r == s && err < 0.0)) r = std::nextafter(r, -std::numeric_limits<float>::infinity());
    return r;
}
float f32_add_ru(float a, float b) {
    const double da = (double) a, db = (double) b;
    const double s = da + db, bb = s - da;
    const double err = (da - (s - bb)) + (db - bb);
    return f32_from_f64_ru(s, err);
}
float f32_add_rd(float a, float b) {
    const double da = (double) a, db = (double) b;
    const double s = da + db, bb = s - da;
    const double err = (da - (s - bb)) + (db - bb);
    return f32_from_f64_rd(s, err);
}
float f32_sub_ru(float a, float b) { return f32_add_ru(a, -b); }
float f32_sub_rd(float a, float b) { return f32_add_rd(a, -b); }
float f32_fma_ru(float a, float b, float c) {
    const double p = (double) a * (double) b;   // exact in binary64
    const double dc = (double) c;
    const double s = p + dc, bb = s - p;
    const double err = (p - (s - bb)) + (dc - bb);
    return f32_from_f64_ru(s, err);
}
float f32_sqrt_ru(float a) {
    if (a <= 0.0f) return 0.0f;
    float r = (float) std::sqrt((double) a);
    if ((double) r * (double) r < (double) a) r = std::nextafter(r, std::numeric_limits<float>::infinity());
    return r;
}

float mma_f16_rn(float c, const double* p) {
    std::vector<double> t(p, p + 16);
    t.push_back(c);
    return (float) fsum(t);
}
float mma_f16_trunc(float c, const double* p) {
    double t[17];
    for (int i = 0; i < 16; ++i) t[i] = p[i];
    t[16] = c;
    int emax = std::numeric_limits<int>::min();
    for (double v : t)
        if (v != 0.0) { int e; std::frexp(v, &e); emax = std::max(emax, e); }
    if (emax == std::numeric_limits<int>::min()) return 0.0f;
    std::vector<double> a;
    for (double v : t) {
        const double q = std::ldexp(1.0, emax - 24);
        a.push_back(std::trunc(v / q) * q);
    }
    const double s = fsum(a);
    if (s == 0.0) return 0.0f;
    int e;
    std::frexp(s, &e);
    return trunc_to(s, e - 24);
}

void key_norms_f16_both(const float* k, float& kf_f64, float& kd_f64, uint32_t& bf16_f64,
                        float& kf_f32, float& kd_f32, uint32_t& bf16_f32) {
    double sf64 = 0.0, sd64 = 0.0;
    float sf32 = 0.0f, sd32 = 0.0f;
    bool bad = false;
    for (int i = 0; i < 128; ++i) {
        const float x = k[i];
        if (!(std::fabs(x) <= tp::kF16MaxFinite)) { bad = true; continue; }
        const float xh = tp::tf32_rna_host(x);
        const float xl = tp::tf32_rna_host(x - xh);
        const float xf = tp::f16_rn_host(x);
        const double d64 = std::fmax(std::fabs(((double) xh - (double) xf) + (double) xl), std::fabs((double) xl));
        sf64 += (double) xf * (double) xf;
        sd64 += d64 * d64;
        const float d_lo = f32_add_rd(f32_sub_rd(xh, xf), xl);
        const float d_hi = f32_add_ru(f32_sub_ru(xh, xf), xl);
        const float d32 = std::fmax(std::fmax(std::fabs(d_lo), std::fabs(d_hi)), std::fabs(xl));
        CHECK((double) d32 >= d64, "FP32 d upper bound violated: %.9g < %.9g (x=%.9g)", (double) d32, d64, (double) x);
        sf32 = f32_fma_ru(xf, xf, sf32);
        sd32 = f32_fma_ru(d32, d32, sd32);
    }
    if (bad) {
        kf_f64 = kd_f64 = kf_f32 = kd_f32 = std::numeric_limits<float>::infinity();
        bf16_f64 = bf16_f32 = 0x7f807f80u;
        return;
    }
    kf_f64 = up(std::sqrt(sf64));
    kd_f64 = up(std::sqrt(sd64));
    bf16_f64 = tp::pack_kn_bf16_host(kf_f64, kd_f64);
    kf_f32 = f32_sqrt_ru(sf32);
    kd_f32 = f32_sqrt_ru(sd32);
    bf16_f32 = tp::pack_kn_bf16_host(kf_f32, kd_f32);
}

void test_f16_fp32_norm() {
    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> expo(-26, 15), coin(0, 9);
    auto worst = [&](float sign) {
        uint32_t b = 0x3f800000u | ((rng() & 0x3ffu) << 13) | 0x0fffu;
        float f;
        std::memcpy(&f, &b, 4);
        return sign * std::ldexp(f, std::min(14, expo(rng)));
    };

    double max_ratio_rnd = 0.0, max_ratio_tr = 0.0, max_eps_inflate = 0.0;
    for (int mode = 0; mode < 5; ++mode) {
        for (int n = 0; n < 800; ++n) {
            Pair x;
            x.q.resize(512);
            x.k.resize(128);
            for (int i = 0; i < 128; ++i) {
                float v;
                if (mode == 0) v = nd(rng);
                else if (mode == 1) v = coin(rng) == 0 ? 0.0f : std::ldexp(nd(rng), expo(rng));
                else if (mode == 2) v = (i == 0) ? tp::kF16MaxFinite : ((i == 1) ? 0x1p-25f : nd(rng) * 0.01f);
                else if (mode == 3) v = worst(nd(rng) > 0 ? 1.0f : -1.0f);
                else v = (float) ((int) (rng() % 7) - 3);
                if (std::fabs(v) > tp::kF16MaxFinite) v = std::copysign(tp::kF16MaxFinite, v);
                x.k[i] = v;
            }
            for (int h = 0; h < 4; ++h) {
                for (int i = 0; i < 128; ++i) {
                    float v = (mode == 3) ? x.k[i] : (mode == 1 ? (coin(rng) == 0 ? 0.0f : std::ldexp(nd(rng), expo(rng))) : nd(rng));
                    if (mode == 2 && i == 0) v = 0x1p-14f - 0x1p-25f;
                    if (std::fabs(v) > tp::kF16MaxFinite) v = std::copysign(tp::kF16MaxFinite, v);
                    x.q[h * 128 + i] = v;
                }
            }
            float kf64, kd64, kf32, kd32;
            uint32_t pk64, pk32;
            key_norms_f16_both(x.k.data(), kf64, kd64, pk64, kf32, kd32, pk32);
            float bkf64, bkd64, bkf32, bkd32;
            tp::unpack_kn_bf16_host(pk64, bkf64, bkd64);
            tp::unpack_kn_bf16_host(pk32, bkf32, bkd32);
            CHECK(kf32 >= kf64 || std::fabs((double) kf32 - (double) kf64) <= 0.0, "kf32 < kf64");
            CHECK(kd32 >= kd64 || std::fabs((double) kd32 - (double) kd64) <= 0.0, "kd32 < kd64");
            CHECK(bkf32 >= kf64 && bkd32 >= kd64, "BF16 packed FP32 norm under-bounded exact norm");

            double a64 = 0.0, c64 = 0.0;
            float a32 = 0.0f, c32 = 0.0f;
            for (int h = 0; h < 4; ++h) {
                float qf64, qd64, qf32, qd32;
                uint32_t dummy1, dummy2;
                key_norms_f16_both(x.q.data() + h * 128, qf64, qd64, dummy1, qf32, qd32, dummy2);
                a64 += (double) qf64;
                c64 += (double) qd64;
                a32 = f32_add_ru(a32, qf32);
                c32 = f32_add_ru(c32, qd32);
            }
            double P64d, Q64d;
            tp::coefficients_f16(a64, c64, P64d, Q64d);
            const float P64 = up(P64d), Q64 = up(Q64d);
            float P32 = 0.0f, Q32 = 0.0f;
            tp::coefficients_f16_f32_ru(a32, c32, P32, Q32);
            CHECK((double) P32 >= P64d && (double) Q32 >= Q64d,
                  "FP32 coeffs under-bounded exact coeffs: P32=%.9g < %.9g or Q32=%.9g < %.9g",
                  (double) P32, P64d, (double) Q32, Q64d);

            const float eps64 = f32_fma_ru(P64, bkd64, f32_fma_ru(Q64, bkf64, tp::kAbs));
            const float eps32 = f32_fma_ru(P32, bkd32, f32_fma_ru(Q32, bkf32, tp::kAbs));
            CHECK(eps32 >= eps64 || (eps32 <= tp::kMaxEps && eps32 >= eps64 * 0.999999f), "eps32 regression");
            if (eps64 > 1e-20f && eps64 <= tp::kMaxEps) {
                max_eps_inflate = std::max(max_eps_inflate, (double) eps32 / (double) eps64);
            }

            // Verify actual |S1_f16 - S3_3xtf32| <= eps32 under both rounding and truncating MMA models.
            for (int model = 0; model < 2; ++model) {
                float s1_f16 = 0.0f, s3 = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    float c1 = 0.0f, c3 = 0.0f;
                    for (int st = 0; st < 8; ++st) {
                        double pf[16];
                        for (int j = 0; j < 16; ++j) {
                            const int idx = 16 * st + j;
                            pf[j] = (double) tp::f16_rn_host(x.q[h * 128 + idx]) * (double) tp::f16_rn_host(x.k[idx]);
                        }
                        c1 = model ? mma_f16_trunc(c1, pf) : mma_f16_rn(c1, pf);
                    }
                    for (int st = 0; st < 16; ++st) {
                        double p_hh[8], p_lh[8], p_hl[8];
                        for (int j = 0; j < 8; ++j) {
                            const int idx = 8 * st + j;
                            const Op qop = split(x.q[h * 128 + idx]), kop = split(x.k[idx]);
                            p_hh[j] = (double) qop.h * kop.h;
                            p_lh[j] = (double) qop.l * kop.h;
                            p_hl[j] = (double) qop.h * kop.l;
                        }
                        c3 = model ? mma_trunc(c3, p_lh) : mma_rn(c3, p_lh);
                        c3 = model ? mma_trunc(c3, p_hl) : mma_rn(c3, p_hl);
                        c3 = model ? mma_trunc(c3, p_hh) : mma_rn(c3, p_hh);
                    }
                    s1_f16 += c1 > 0.0f ? c1 : 0.0f;
                    s3 += c3 > 0.0f ? c3 : 0.0f;
                }
                const double d = std::fabs((double) s1_f16 - (double) s3);
                CHECK(d <= (double) eps32, "FP32 norm bound failed (mode %d model %d): |S1_f16-S3|=%.9g > eps32=%.9g",
                      mode, model, d, (double) eps32);
                if (model == 0) max_ratio_rnd = std::max(max_ratio_rnd, d / (double) eps32);
                else max_ratio_tr = std::max(max_ratio_tr, d / (double) eps32);
            }
        }
    }
    // Fail-closed overflow / non-finite guard checks: 65504.0f finite, 65505.0f / +inf / -inf / NaN -> 0x7f807f80u.
    {
        std::vector<float> v(128, 1.0f);
        float kf64, kd64, kf32, kd32;
        uint32_t pk64, pk32;
        v[0] = tp::kF16MaxFinite;
        key_norms_f16_both(v.data(), kf64, kd64, pk64, kf32, kd32, pk32);
        CHECK(pk32 != 0x7f807f80u && std::isfinite(kf32) && std::isfinite(kd32), "65504.0f must remain finite");
        for (float bad_v : {65505.0f, -65520.0f, std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            v[0] = bad_v;
            key_norms_f16_both(v.data(), kf64, kd64, pk64, kf32, kd32, pk32);
            CHECK(pk32 == 0x7f807f80u && pk64 == 0x7f807f80u, "bad value must fail closed to 0x7f807f80u");
        }
    }
    CHECK(max_eps_inflate <= 1.02, "FP32 norm inflated eps too much: %.6f", max_eps_inflate);
    std::printf("f16 fp32_norm: 4000 cases, max |S1_f16-S3|/eps32 %.4f (rounding), %.4f (truncating), max eps32/eps64 %.6f\n",
                max_ratio_rnd, max_ratio_tr, max_eps_inflate);
}

// ---- 5. STRATA_SELECT_TIE_FAST=1 and STRATA_SELECT_F16_FAST=1 host invariants
void test_tie_fast_and_f16_fast() {
    auto select_8bit_host = [](const std::vector<uint32_t>& keys, const std::vector<int>& weights, int width,
                               int npass, bool tie_fast, int& passes_run) -> uint32_t {
        uint32_t prefix = 0u;
        int above = 0;
        const uint32_t keep_mask = (npass == 4) ? 0xffffffffu : (0xffffffffu << (32 - npass * 8));
        passes_run = 0;
        for (int pass = 0; pass < npass; ++pass) {
            ++passes_run;
            const int shift = 24 - pass * 8;
            const uint32_t hi_mask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
            int hist[256] = {};
            uint32_t bmin = 0xffffffffu, bmax = 0u;
            bool hit = false;
            for (size_t i = 0; i < keys.size(); ++i) {
                const uint32_t k = keys[i];
                if ((k & hi_mask) == prefix) {
                    hist[(k >> shift) & 255u] += weights[i];
                    if (k < bmin) bmin = k;
                    if (k > bmax) bmax = k;
                    hit = true;
                }
            }
            if (tie_fast && hit && bmin <= bmax && ((bmin & keep_mask) == (bmax & keep_mask)) &&
                above + hist[(bmin >> shift) & 255u] >= width) {
                prefix = bmin & keep_mask;
                break;
            }
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            prefix |= ((uint32_t) d << shift);
            above = cum;
        }
        return prefix;
    };

    std::mt19937 rng(998877);
    int64_t saved_passes = 0, total_cases = 0;
    for (int kind = 0; kind < 7; ++kind) {
        for (int rep = 0; rep < 30; ++rep) {
            const int n = (kind == 5) ? 1 : (64 + (int) (rng() % 300));
            std::vector<uint32_t> keys((size_t) n);
            std::vector<int> weights((size_t) n, R);
            weights[(size_t) (n - 1)] = 1 + (rep % 4);
            int total_w = 0;
            for (int w : weights) total_w += w;
            for (int i = 0; i < n; ++i) {
                if (kind == 0) keys[(size_t) i] = 0u;
                else if (kind == 1) keys[(size_t) i] = 0xffffffffu;
                else if (kind == 2) keys[(size_t) i] = key(0.0f);
                else if (kind == 3) keys[(size_t) i] = key((float) (rng() % 5));
                else if (kind == 4) keys[(size_t) i] = (i % 3 == 0) ? 0x40a00000u : (uint32_t) rng();
                else if (kind == 5) keys[(size_t) i] = (uint32_t) rng();
                else keys[(size_t) i] = (uint32_t) rng();
            }
            for (int npass : {3, 4}) {
                // Include normal width AND intentional underflow width = total_w + 10.
                for (int width : {1, std::max(1, total_w / 2), total_w, total_w + 10}) {
                    int p_ref = 0, p_fast = 0;
                    const uint32_t k_ref = select_8bit_host(keys, weights, width, npass, false, p_ref);
                    const uint32_t k_fast = select_8bit_host(keys, weights, width, npass, true, p_fast);
                    CHECK(k_ref == k_fast, "tie_fast mismatch (kind=%d npass=%d w=%d/%d): got 0x%08x != ref 0x%08x",
                          kind, npass, width, total_w, k_fast, k_ref);
                    saved_passes += (p_ref - p_fast);
                    ++total_cases;
                }
            }
        }
    }
    CHECK(saved_passes > 0, "tie_fast short-circuit must trigger and save passes");

    // Verify STRATA_SELECT_F16_FAST=1 tp_pack_keys XOR-swizzle (s_f16[8][64]) matches baseline s_f16[8][65] bit-for-bit.
    uint32_t ref_s[8][65] = {};
    uint32_t fast_s[8][64] = {};
    for (int r = 0; r < 8; ++r) {
        for (int c4 = 0; c4 < 32; ++c4) {
            const uint32_t p0 = (uint32_t) ((r << 16) | (2 * c4));
            const uint32_t p1 = (uint32_t) ((r << 16) | (2 * c4 + 1));
            ref_s[r][2 * c4] = p0;
            ref_s[r][2 * c4 + 1] = p1;
            const int col2 = (2 * c4) ^ ((r & 7) << 2);
            const bool swap_odd = ((c4 >> 2) & 1) != 0;
            fast_s[r][col2] = swap_odd ? p1 : p0;
            fast_s[r][col2 + 1] = swap_odd ? p0 : p1;
        }
    }
    for (int t = 0; t < 128; ++t) {
        const int s = t >> 4, lane16 = t & 15, r = lane16 >> 1, tig0 = (lane16 & 1) * 2;
        const int cols[4] = {8 * s + tig0, 8 * s + 4 + tig0, 8 * s + tig0 + 1, 8 * s + 4 + tig0 + 1};
        for (int j = 0; j < 4; ++j) {
            const int col = cols[j];
            const uint32_t got = fast_s[r][col ^ ((r & 7) << 2) ^ ((col >> 3) & 1)];
            CHECK(got == ref_s[r][col], "tp_pack_keys<true> swizzle mismatch at t=%d j=%d", t, j);
        }
    }

    // Verify SmemTcV2F16Fast red[4][32][32] XOR-swizzle and odd-row lead=0..3 alignment mapping.
    uint32_t red_fast[4][32][32] = {};
    for (int h = 0; h < 4; ++h)
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; c += 2) {
                const int cs = c ^ ((r & 3) << 3);
                CHECK((cs & 1) == 0 && cs >= 0 && cs + 1 < 32, "red swizzle must stay 8B-aligned");
                red_fast[h][r][cs] = (uint32_t) ((h << 16) | (r << 8) | c);
                red_fast[h][r][cs + 1] = (uint32_t) ((h << 16) | (r << 8) | (c + 1));
            }
    for (int h = 0; h < 4; ++h)
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c) {
                const uint32_t got = red_fast[h][r][c ^ ((r & 3) << 3)];
                CHECK(got == (uint32_t) ((h << 16) | (r << 8) | c), "red XOR swizzle mismatch");
            }

    std::printf("tie_fast & f16_fast: %lld radix cases bit-exact (%lld passes saved); swizzles verified\n",
                (long long) total_cases, (long long) saved_passes);
}

}  // namespace

int main() {
    test_tf32();
    test_bound();
    test_rule();
    test_f16_fp32_norm();
    test_tie_fast_and_f16_fast();
    if (g_fail) {
        std::fprintf(stderr, "FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::puts("PASS: qsa_two_pass_test (TF32 split, bound, cut-off rule, FP32 norm, tie_fast, f16_fast)");
    return 0;
}
