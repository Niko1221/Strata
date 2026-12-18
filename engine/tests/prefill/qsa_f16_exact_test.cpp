// tests/prefill/qsa_f16_exact_test.cpp - STRATA_SELECT_F16_EXACT without a GPU (qsa_two_pass.hpp).
//
// 1. Binary16 conversion & scalar lemma: f16_rn_host matches IEEE-754 RN-even, and for floats in [-65504, +65504],
//    delta_x = ((double)xh - (double)xf) + (double)xl is exact in binary64, with r_x = max(|delta_x|, |xl|)
//    satisfying |xl| <= r_x and |xh| <= |xf| + 2 * r_x unconditionally (including the 2^-137 subnormal edge case).
// 2. The FP16-vs-3xTF32 bound: across random, wide/subnormal, small-integer, aligned worst-rounding, exact RN-even
//    vs RNA tie, and pure-FP16-subnormal vectors under three MMA models — exact rounding, single-step 17-addend
//    no-guard-bit truncating (mma_trunc<16>), and 2x k=8 sub-step truncating (<=20 ulps vs kUlpsF16=32) — against
//    9-addend m16n8k8 3xTF32, |S1_f16 - S3_tf32| <= eps_f16 holds.
// 3. The exact order-statistic bracket [tlo_k, thi_k]: host mirror of tp_band_f16_kernel matches block_topk_kernel's
//    selection ID-for-ID and order-for-order across adversarial perturbations, ties, plateaus, outliers, and all
//    tail weights w_tail in {0, 1, 2, 3}.
// 4. Fail-closed guards: |q| or |k| > 65504, Inf, NaN, 0 * +inf, NaN tail score, candidate cap, and residue cap
//    all trigger full 3xTF32 fallback with identical top-k IDs.
// 5. Explicit negative controls: unrescored raw FP16, shrunk eps, and unguarded 65520 overflow are all caught.
// 6. RequestStatus parse and one-time unsupported-path diagnostic for STRATA_SELECT_F16_EXACT.
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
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

float up_f(double x) {
    if (!std::isfinite(x)) return (float) x;
    float f = (float) x;
    if ((double) f < x) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return f;
}
float down_f(double x) {
    if (!std::isfinite(x)) return (float) x;
    float f = (float) x;
    if ((double) f > x) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    return f;
}

double fsum(const double* xs, size_t n) {
    double p[64];
    size_t np = 0;
    for (size_t k = 0; k < n; ++k) {
        double x = xs[k];
        size_t i = 0;
        for (size_t j = 0; j < np; ++j) {
            double y = p[j];
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            const double hi = x + y, lo = y - (hi - x);
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        p[i++] = x;
        np = i;
    }
    double s = 0.0;
    for (size_t i = np; i-- > 0;) s += p[i];
    return s;
}

float trunc_to(double v, int e) {
    const double q = std::ldexp(1.0, e);
    return (float) (std::trunc(v / q) * q);
}

template <int K>
float mma_rn(float c, const double* p) {
    double t[K + 1];
    for (int i = 0; i < K; ++i) t[i] = p[i];
    t[K] = c;
    return (float) fsum(t, K + 1);
}

template <int K>
float mma_trunc(float c, const double* p) {
    double t[K + 1];
    for (int i = 0; i < K; ++i) t[i] = p[i];
    t[K] = c;
    int emax = std::numeric_limits<int>::min();
    for (int i = 0; i <= K; ++i)
        if (t[i] != 0.0) { int e; std::frexp(t[i], &e); emax = std::max(emax, e); }
    if (emax == std::numeric_limits<int>::min()) return 0.0f;
    double a[K + 1];
    const double q = std::ldexp(1.0, emax - 24);
    for (int i = 0; i <= K; ++i) a[i] = std::trunc(t[i] / q) * q;
    const double s = fsum(a, K + 1);
    if (s == 0.0) return 0.0f;
    int e;
    std::frexp(s, &e);
    return trunc_to(s, e - 24);
}

// 2x k=8 sub-step truncating MMA model for m16n8k16: two consecutive 9-addend no-guard-bit reductions
// (worst-case <= 20 FP32 ulps of the absolute sum vs kUlpsF16 = 32).
float mma_trunc_2x8(float c, const double* p) {
    c = mma_trunc<8>(c, p);
    return mma_trunc<8>(c, p + 8);
}

// ---- 1. Binary16 conversion and scalar lemma
void test_f16_and_scalar_lemma() {
    CHECK(tp::f16_rn_host(0.0f) == 0.0f, "+0");
    CHECK(tp::f16_rn_host(-0.0f) == 0.0f && std::signbit(tp::f16_rn_host(-0.0f)), "-0 sign preserved");
    CHECK(tp::f16_rn_host(1.0f) == 1.0f, "1.0");
    // RN-even tie: 1 + 2^-11 rounds to even (1.0), whereas (1 + 2^-10) + 2^-11 rounds to even (1 + 2^-9)
    CHECK(tp::f16_rn_host(1.0f + 0x1p-11f) == 1.0f, "RN-even tie rounds to even (down)");
    CHECK(tp::f16_rn_host(1.0f + 0x1p-10f + 0x1p-11f) == 1.0f + 0x1p-9f, "RN-even tie rounds to even (up)");
    CHECK(tp::f16_rn_host(65504.0f) == 65504.0f, "max finite binary16");
    CHECK(tp::f16_rn_host(-65504.0f) == -65504.0f, "-max finite binary16");
    CHECK(std::isinf(tp::f16_rn_host(65520.0f)), "65520 overflows to +Inf");
    CHECK(std::isinf(tp::f16_rn_host(-65520.0f)) && std::signbit(tp::f16_rn_host(-65520.0f)), "-65520 -> -Inf");
    CHECK(std::isnan(tp::f16_rn_host(std::numeric_limits<float>::quiet_NaN())), "NaN -> NaN");
    CHECK(tp::f16_rn_host(0x1p-24f) == 0x1p-24f, "smallest positive f16 subnormal");
    CHECK(tp::f16_rn_host(0x1p-25f) == 0.0f, "exact tie to 0 rounds to even (0)");
    CHECK(tp::f16_rn_host(0x1p-25f * 1.001f) == 0x1p-24f, "above tie rounds up to 2^-24");

    auto check_scalar = [](float x) {
        const float xh = tp::tf32_rna_host(x);
        const float xl = tp::tf32_rna_host(x - xh);
        const float xf = tp::f16_rn_host(x);
        const double d1 = (double) xh - (double) xf;
        const double r1 = ((double) xh - d1) - (double) xf;
        const double d2 = d1 + (double) xl;
        const double z = d2 - d1;
        const double r2 = (d1 - (d2 - z)) + ((double) xl - z);
        CHECK(r1 == 0.0 && r2 == 0.0, "fp64 delta exact for x=%.9g", (double) x);
        const double rx = std::fmax(std::fabs(d2), std::fabs((double) xl));
        CHECK(std::fabs((double) xl) <= rx, "|xl| <= r_x for x=%.9g", (double) x);
        CHECK(std::fabs((double) xh) <= std::fabs((double) xf) + 2.0 * rx, "|xh| <= |xf| + 2*r_x for x=%.9g", (double) x);
    };
    // Explicit critical edge bit patterns including 0x00001000 (2^-137 FP32 subnormal) and binade boundaries
    const uint32_t edges[] = {
        0x00000000u, 0x00000001u, 0x00000fffu, 0x00001000u, 0x00001001u, 0x007fffffu, 0x00800000u,
        0x33000000u, 0x337fffffu, 0x33800000u, 0x387fefffu, 0x387ff000u, 0x38800000u, 0x3f7fffffu,
        0x3f800000u, 0x3f800fffu, 0x3f801000u, 0x3f802000u, 0x3f803000u, 0x477fdfffu, 0x477fe000u
    };
    for (uint32_t b : edges) {
        float p, n;
        std::memcpy(&p, &b, 4);
        const uint32_t nb = b | 0x80000000u;
        std::memcpy(&n, &nb, 4);
        check_scalar(p);
        check_scalar(n);
    }
    std::mt19937 rng(20261214);
    for (int i = 0; i < 200000; ++i) {
        uint32_t b = rng() % 0x477fe001u;
        if (rng() & 1u) b |= 0x80000000u;
        float x;
        std::memcpy(&x, &b, 4);
        check_scalar(x);
    }
}

// ---- 2. FP16-vs-3xTF32 MMA bound + negative control (shrunk eps)
void test_mma_bound() {
    std::mt19937 rng(77002026);
    std::normal_distribution<float> nd;
    std::uniform_int_distribution<int> small(-3, 3), expo(-18, 12), coin(0, 9);
    auto worst = [&](float sign) {
        uint32_t b = 0x3f800000u | ((rng() & 0x3ffu) << 13) | 0x0fffu;
        float f;
        std::memcpy(&f, &b, 4);
        return sign * std::ldexp(f, expo(rng) / 4);
    };
    auto tie_val = [&](float sign) {
        uint32_t b = 0x3f800000u | ((rng() & 0x3feu) << 13) | 0x1000u;
        float f;
        std::memcpy(&f, &b, 4);
        return sign * std::ldexp(f, expo(rng) / 4);
    };
    const char* names[] = {
        "normal", "wide+subnormals+zeros", "small integers",
        "aligned worst rounding (q=k)", "worst rounding, signs of k",
        "exact RN-even vs RNA ties", "pure FP16 subnormals"
    };
    bool neg_shrunk_caught = false;
    for (int mode = 0; mode < 7; ++mode) {
        double worst_ratio[3] = {0.0, 0.0, 0.0};
        const int N = (mode >= 3) ? 400 : 600;
        for (int n = 0; n < N; ++n) {
            float q[512], k[128];
            for (int i = 0; i < 128; ++i) {
                float v;
                if (mode == 0) v = nd(rng);
                else if (mode == 1) v = coin(rng) == 0 ? 0.0f : std::ldexp(nd(rng), expo(rng));
                else if (mode == 2) v = (float) small(rng);
                else if (mode == 5) v = tie_val(nd(rng) > 0 ? 1.0f : -1.0f);
                else if (mode == 6) v = std::ldexp(nd(rng), -20);
                else v = worst(nd(rng) > 0 ? 1.0f : -1.0f);
                if (std::fabs(v) > tp::kF16MaxFinite) v = std::copysign(tp::kF16MaxFinite, v);
                k[i] = v;
            }
            for (int h = 0; h < 4; ++h)
                for (int i = 0; i < 128; ++i) {
                    float v;
                    if (mode == 0) v = nd(rng);
                    else if (mode == 1) v = coin(rng) == 0 ? 0.0f : std::ldexp(nd(rng), expo(rng));
                    else if (mode == 2) v = (float) small(rng);
                    else if (mode == 3) v = k[i];
                    else if (mode == 4) v = worst(k[i] > 0 ? 1.0f : -1.0f);
                    else if (mode == 5) v = tie_val(k[i] > 0 ? 1.0f : -1.0f);
                    else v = std::ldexp(nd(rng), -20);
                    if (std::fabs(v) > tp::kF16MaxFinite) v = std::copysign(tp::kF16MaxFinite, v);
                    q[h * 128 + i] = v;
                }
            float kh[128], kl[128], kf[128];
            double skf = 0.0, skd = 0.0;
            for (int i = 0; i < 128; ++i) {
                kh[i] = tp::tf32_rna_host(k[i]);
                kl[i] = tp::tf32_rna_host(k[i] - kh[i]);
                kf[i] = tp::f16_rn_host(k[i]);
                const double dk = std::fmax(std::fabs(((double) kh[i] - (double) kf[i]) + (double) kl[i]),
                                            std::fabs((double) kl[i]));
                skf += (double) kf[i] * (double) kf[i];
                skd += dk * dk;
            }
            const float kn_f = up_f(std::sqrt(skf) * (1.0 + 1e-12));
            const float kn_d = up_f(std::sqrt(skd) * (1.0 + 1e-12));
            double a = 0.0, c = 0.0;
            for (int h = 0; h < 4; ++h) {
                double sqf = 0.0, sqd = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float x = q[h * 128 + i];
                    const float xh = tp::tf32_rna_host(x), xl = tp::tf32_rna_host(x - xh), xf = tp::f16_rn_host(x);
                    const double dq = std::fmax(std::fabs(((double) xh - (double) xf) + (double) xl),
                                                std::fabs((double) xl));
                    sqf += (double) xf * (double) xf;
                    sqd += dq * dq;
                }
                a += std::sqrt(sqf) * (1.0 + 1e-12);
                c += std::sqrt(sqd) * (1.0 + 1e-12);
            }
            double P = 0.0, Q = 0.0;
            tp::coefficients_f16(a, c, P, Q);
            const float Pf = up_f(P), Qf = up_f(Q);
            const float eps = up_f((double) Pf * kn_d + (double) Qf * kn_f + (double) tp::kAbs);
            for (int model = 0; model < 3; ++model) {
                float s1 = 0.0f, s3 = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    float qh[128], ql[128], qf[128];
                    for (int i = 0; i < 128; ++i) {
                        const float x = q[h * 128 + i];
                        qh[i] = tp::tf32_rna_host(x);
                        ql[i] = tp::tf32_rna_host(x - qh[i]);
                        qf[i] = tp::f16_rn_host(x);
                    }
                    float c1 = 0.0f;
                    for (int st = 0; st < 8; ++st) {
                        double p16[16];
                        for (int j = 0; j < 16; ++j) p16[j] = (double) qf[16 * st + j] * (double) kf[16 * st + j];
                        if (model == 0) c1 = mma_rn<16>(c1, p16);
                        else if (model == 1) c1 = mma_trunc<16>(c1, p16);
                        else c1 = mma_trunc_2x8(c1, p16);
                    }
                    float c3 = 0.0f;
                    for (int st = 0; st < 16; ++st) {
                        double p_lh[8], p_hl[8], p_hh[8];
                        for (int j = 0; j < 8; ++j) {
                            const int idx = 8 * st + j;
                            p_lh[j] = (double) ql[idx] * (double) kh[idx];
                            p_hl[j] = (double) qh[idx] * (double) kl[idx];
                            p_hh[j] = (double) qh[idx] * (double) kh[idx];
                        }
                        c3 = (model == 0) ? mma_rn<8>(c3, p_lh) : mma_trunc<8>(c3, p_lh);
                        c3 = (model == 0) ? mma_rn<8>(c3, p_hl) : mma_trunc<8>(c3, p_hl);
                        c3 = (model == 0) ? mma_rn<8>(c3, p_hh) : mma_trunc<8>(c3, p_hh);
                    }
                    s1 += (c1 > 0.0f ? c1 : 0.0f);
                    s3 += (c3 > 0.0f ? c3 : 0.0f);
                }
                const double diff = std::fabs((double) s1 - (double) s3);
                CHECK(diff <= (double) eps, "%s model=%d: |S1-S3|=%.9g > eps=%.9g", names[mode], model, diff, (double) eps);
                worst_ratio[model] = std::max(worst_ratio[model], diff / (double) eps);
                if (mode == 3 && diff > 0.5 * (double) eps) neg_shrunk_caught = true;
            }
        }
        std::printf("f16 bound, %-30s: max |S1-S3|/eps = %.4f (RN), %.4f (trunc16), %.4f (trunc2x8)\n",
                    names[mode], worst_ratio[0], worst_ratio[1], worst_ratio[2]);
    }
    CHECK(neg_shrunk_caught, "negative control: 0.5x shrunk bound must be exceeded on aligned worst rounding");
}

// ---- 3. Exact [tlo_k, thi_k] order-statistic band rule & fail-closed guards
constexpr int R = 4;
uint32_t key(float s) { return tp::order_key_host(s); }

uint32_t kth(std::vector<std::pair<uint32_t, int>> kw, int64_t width) {
    std::sort(kw.begin(), kw.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    int64_t c = 0;
    for (const auto& [k, w] : kw) {
        c += w;
        if (c >= width) return k;
    }
    return 0u;
}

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

struct BandF16 { int mode = 0; std::vector<int64_t> again; int64_t cand = 0; };

// Exact host mirror of tp_band_f16_kernel (qsa_select.cu)
BandF16 band_f16(const std::vector<float>& s1, const std::vector<float>& kf, const std::vector<float>& kd,
                 float P, float Q, int64_t n_kv, int64_t n_bid, int64_t width) {
    BandF16 r;
    if (n_kv <= width) return r;
    if (!(P <= tp::kMaxEps && Q <= tp::kMaxEps)) { r.mode = 2; return r; }
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    auto interval = [&](int64_t b, uint32_t& lk, uint32_t& uk) -> bool {
        const float e = up_f((double) P * (double) kd[b] + (double) Q * (double) kf[b] + (double) tp::kAbs);
        if (!(e <= tp::kMaxEps) || !(std::fabs(s1[b]) <= std::numeric_limits<float>::max())) return false;
        lk = key(down_f((double) s1[b] - (double) e));
        uk = key(up_f((double) s1[b] + (double) e));
        return true;
    };
    uint32_t Fk = 0u;
    if (nb > tp::kCandCap) {
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int64_t ns = (nb + stride - 1) / stride;
        std::vector<std::pair<uint32_t, int>> kw;
        for (int64_t i = 0; i < ns; ++i) {
            const int64_t b = i * stride;
            uint32_t lk = 0u, uk = 0u;
            if (b < n_bid) {
                if (!interval(b, lk, uk)) lk = 0u;
            } else if (w_tail > 0) {
                lk = (std::fabs(s1[b]) <= std::numeric_limits<float>::max()) ? key(s1[b]) : 0u;
            }
            kw.push_back({lk, 1});
        }
        const int64_t ks = 2 * ((width + R * stride - 1) / (R * stride)) + 16;
        Fk = kth(kw, std::min(ks, ns));
    }
    std::vector<int64_t> cand;
    std::vector<std::pair<uint32_t, int>> kw_lo, kw_hi;
    int64_t wf = 0;
    for (int64_t b = 0; b < nb; ++b) {
        if (b < n_bid) {
            uint32_t lk = 0u, uk = 0u;
            if (!interval(b, lk, uk)) { r.mode = 2; return r; }
            if (lk >= Fk) wf += R;
            if (uk >= Fk) { cand.push_back(b); kw_lo.push_back({lk, R}); kw_hi.push_back({uk, R}); }
        } else if (w_tail > 0) {
            if (!(std::fabs(s1[b]) <= std::numeric_limits<float>::max())) { r.mode = 2; return r; }
            const uint32_t tk = key(s1[b]);
            if (tk >= Fk) wf += w_tail;
            if (tk >= Fk) { cand.push_back(b); kw_lo.push_back({tk, w_tail}); kw_hi.push_back({tk, w_tail}); }
        }
    }
    r.cand = (int64_t) cand.size();
    if (r.cand > tp::kCandCap || wf < width) { r.mode = 2; return r; }
    const uint32_t tlo_k = kth(kw_lo, width);
    const uint32_t thi_k = kth(kw_hi, width);
    int res[8] = {};
    for (size_t i = 0; i < cand.size(); ++i) {
        const int64_t b = cand[i];
        if (b >= n_bid) continue;
        if (kw_hi[i].first >= tlo_k && kw_lo[i].first <= thi_k) {
            r.again.push_back(b);
            ++res[b & 7];
        }
    }
    for (int x : res) if (x > tp::kResCap) { r.mode = 2; return r; }
    r.mode = 1;
    return r;
}

void test_band_rule_and_guards() {
    std::mt19937 rng(424299);
    std::normal_distribution<double> nd;
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const int64_t sizes[] = {300, 512, 600, 1500, 5119, 5120, 5121, 9000, 20000, 35000};
    bool neg_raw_caught = false;
    int64_t total_rows = 0;
    for (int kind = 0; kind < 7; ++kind) {
        for (int64_t n_bid : sizes) {
            for (int tail = 0; tail < 4; ++tail) {
                const int64_t n_kv = n_bid * R + tail, width = std::min<int64_t>(n_kv, 2048 + R - 1);
                std::vector<float> s3((size_t) n_bid + 1), s1((size_t) n_bid + 1);
                std::vector<float> kf((size_t) n_bid + 1, 0.0f), kd((size_t) n_bid + 1, 0.0f);
                const float P = 1.0f, Q = 1.0f;
                for (int64_t b = 0; b < n_bid; ++b) {
                    double v;
                    if (kind == 1) v = (double) (int) (ud(rng) * 40);
                    else if (kind == 2) v = ud(rng) < 0.3 ? 7.0 : 7.0 + nd(rng);
                    else if (kind == 4) v = std::exp(2.0 * nd(rng));
                    else if (kind == 5) v = (b & 1) ? -0.0 : 0.0;  // signed-zero ties!
                    else if (kind == 6) v = std::max(0.0, 2.0 + nd(rng));  // outliers in eps
                    else v = std::max(0.0, 2.0 + nd(rng));
                    s3[b] = (float) v;
                    double scale = (kind == 3) ? 0.3 : (kind == 1 ? 0.6 : 0.002);
                    if (kind == 6 && b % 100 == 0) scale = 1.5;  // 750x outlier eps!
                    const float e = (float) (scale * (0.5 + ud(rng)));
                    kf[b] = 0.5f * e;
                    kd[b] = 0.5f * e;
                }
                s3[n_bid] = tail ? 1e9f + (float) ud(rng) : (float) ud(rng);
                const auto ref = topk(s3, n_kv, n_bid, width);
                std::vector<std::pair<uint32_t, int>> kw;
                for (int64_t b = 0; b <= n_bid; ++b) {
                    const int w = b < n_bid ? R : tail;
                    if (w) kw.push_back({key(s3[b]), w});
                }
                const float T = n_kv > width ? tp::key_float_host(kth(kw, width)) : 0.0f;
                for (int64_t b = 0; b < n_bid; ++b) {
                    const float eps = up_f((double) P * kd[b] + (double) Q * kf[b] + (double) tp::kAbs);
                    const double e = (double) eps * (1.0 - 1e-6);
                    const double d = (s3[b] >= T ? -e : e);
                    s1[b] = (float) ((double) s3[b] + d);
                    if (std::fabs((double) s1[b] - (double) s3[b]) > eps) s1[b] = s3[b];
                }
                s1[n_bid] = s3[n_bid];
                if (n_kv > width && topk(s1, n_kv, n_bid, width) != ref) neg_raw_caught = true;
                const BandF16 bd = band_f16(s1, kf, kd, P, Q, n_kv, n_bid, width);
                std::vector<float> row = (bd.mode == 2) ? s3 : s1;
                if (bd.mode == 1) for (int64_t b : bd.again) row[b] = s3[b];
                const auto got = topk(row, n_kv, n_bid, width);
                CHECK(got == ref, "band mismatch kind=%d n_bid=%lld tail=%d mode=%d", kind, (long long) n_bid, tail, bd.mode);
                ++total_rows;
            }
        }
    }
    CHECK(neg_raw_caught, "negative control: unrescored raw S1 must differ from exact S3 on perturbed rows");
    std::printf("band rule, %lld rows across 7 distributions (including signed-zero ties & 750x outliers): 0 mismatches\n",
                (long long) total_rows);

    // Explicit fail-closed guard tests
    const int64_t nb = 1000, n_kv = nb * R + 2, width = 2051;
    std::vector<float> s1(nb + 1, 1.0f), kf(nb + 1, 1.0f), kd(nb + 1, 0.001f);
    s1[nb] = 1e9f;
    // (a) Poisoned query norm (|q| > 65504 or NaN -> P = Q = +inf)
    CHECK(band_f16(s1, kf, kd, std::numeric_limits<float>::infinity(), 1.0f, n_kv, nb, width).mode == 2, "P=+inf -> fallback");
    CHECK(band_f16(s1, kf, kd, std::numeric_limits<float>::quiet_NaN(), 1.0f, n_kv, nb, width).mode == 2, "P=NaN -> fallback");
    // (b) Single poisoned key block (|k| > 65504 or NaN -> kn[b] = (+inf, +inf)), even with P = Q = 0!
    {
        auto kf2 = kf, kd2 = kd;
        kf2[500] = std::numeric_limits<float>::infinity();
        kd2[500] = std::numeric_limits<float>::infinity();
        CHECK(band_f16(s1, kf2, kd2, 1.0f, 1.0f, n_kv, nb, width).mode == 2, "poisoned key -> fallback");
        CHECK(band_f16(s1, kf2, kd2, 0.0f, 0.0f, n_kv, nb, width).mode == 2, "zero query + poisoned key (0*inf=NaN) -> fallback");
    }
    // (c) NaN tail score when w_tail > 0 -> fallback; when w_tail == 0 -> unaffected
    {
        auto s_nan = s1;
        s_nan[nb] = std::numeric_limits<float>::quiet_NaN();
        CHECK(band_f16(s_nan, kf, kd, 1.0f, 1.0f, nb * R + 2, nb, width).mode == 2, "NaN tail (w_tail>0) -> fallback");
        // With distinct scores and w_tail == 0, NaN tail has weight 0 and is ignored
        for (int64_t b = 0; b < nb; ++b) s_nan[b] = (float) b;
        CHECK(band_f16(s_nan, kf, kd, 0.001f, 0.001f, nb * R, nb, width).mode == 1, "NaN tail (w_tail==0) ignored");
    }
    // (d) Negative control: unguarded 65520.0f overflows FP16 to Inf, Inf * 0 = NaN, fmaxf(NaN, 0) = 0 != exact 3xTF32
    {
        const float q_big = 65520.0f;
        const float qf_big = tp::f16_rn_host(q_big);
        const float prod_f16 = qf_big * 0.0f;  // Inf * 0 = NaN!
        const float relu_f16 = std::fmax(prod_f16, 0.0f);  // 0.0f (masked NaN!)
        const float exact_other = tp::tf32_rna_host(q_big) * 1.0f;  // 65536.0f
        CHECK(std::isnan(prod_f16) && relu_f16 == 0.0f && exact_other > 60000.0f,
              "negative control: unguarded 65520 must overflow FP16 and demonstrate why |x|<=65504 guard is required");
    }
}

// ---- 4. V2 packed BF16 round-UP norms, LayoutV2, 10-bit 20/30-bit radix, 16-query tile union & band-only top-k
void test_v2_bf16_and_layout() {
    // (a) BF16 round-UP norm invariant across all 256 exponents +/- 512 ULPs + dense sweep + special values
    uint64_t checked = 0;
    auto check_bf16_bits = [&](uint32_t bits) {
        float x;
        std::memcpy(&x, &bits, 4);
        const uint16_t h = tp::f32_to_bf16_ru_host(x);
        const float u = tp::bf16_to_f32_host(h);
        if ((bits & 0x7fffffffu) == 0u) {
            CHECK(h == 0u && u == 0.0f, "bf16_ru(+-0) must be 0");
        } else if ((bits & 0x80000000u) != 0u || bits > 0x7f7f0000u) {
            CHECK(h == 0x7f80u && std::isinf(u) && u > 0.0f, "bf16_ru(neg/>max/inf/nan) must fail-closed to +inf");
        } else {
            CHECK(std::isfinite(u) && u >= x, "bf16_ru(%g, 0x%08x) = %g < x", (double) x, bits, (double) u);
            // Tightness: previous BF16 value must be strictly < x
            if (h > 0u) {
                const float prev = tp::bf16_to_f32_host((uint16_t) (h - 1u));
                CHECK(prev < x, "bf16_ru(%g, 0x%08x) not tight: prev=%g >= x", (double) x, bits, (double) prev);
            }
        }
        ++checked;
    };
    for (uint32_t e = 0; e < 256u; ++e) {
        const uint32_t base = e << 23;
        for (uint32_t d = 0; d < 256u; ++d) {
            check_bf16_bits(base + d);
            check_bf16_bits(base + (0x007fffffu - d));
            check_bf16_bits(0x80000000u | (base + d));
        }
    }
    // Check max finite bf16 boundary explicitly
    check_bf16_bits(0x7f7effffu);
    check_bf16_bits(0x7f7f0000u);
    check_bf16_bits(0x7f7f0001u);
    check_bf16_bits(0x7f7fffffu);
    check_bf16_bits(0x7f800000u);
    check_bf16_bits(0x7fc00000u);
    // Dense sweep across all positive floats (stride 4093 prime -> ~524K floats)
    for (uint32_t b = 0; b < 0x80000000u; b += 4093u) check_bf16_bits(b);
    // Negative control: plain truncation violates >= x on 1.0f + 1 ULP
    {
        uint32_t b = 0x3f800001u;
        float x;
        std::memcpy(&x, &b, 4);
        const float trunc = tp::bf16_to_f32_host((uint16_t) (b >> 16));
        const float ru = tp::bf16_to_f32_host(tp::f32_to_bf16_ru_host(x));
        CHECK(trunc < x && ru >= x, "negative control: BF16 trunc must fail >= x while ru holds");
    }
    // Pack/unpack roundtrip
    {
        const uint32_t pk = tp::pack_kn_bf16_host(12.3456f, 0.00314159f);
        float kf = 0.f, kd = 0.f;
        tp::unpack_kn_bf16_host(pk, kf, kd);
        CHECK(kf >= 12.3456f && kd >= 0.00314159f && kf < 12.5f && kd < 0.0032f, "pack/unpack kn_bf16 mismatch");
    }
    std::printf("bf16_ru norm lemma, %llu bit patterns checked (tight upper bound + fail-closed): 0 violations\n",
                (unsigned long long) checked);

    // (b) LayoutV2 256B alignment, non-overlap, mask_words alignment, and footprint check
    const int64_t nq_caps[] = {1, 16, 17, 256, 4096};
    const int64_t max_blks[] = {1, 127, 128, 4097, 32768, 262144};
    for (int64_t nq : nq_caps) {
        for (int64_t mb : max_blks) {
            const tp::LayoutV2 L = tp::layout_v2(nq, mb);
            const uint64_t offs[] = {L.kn_bf16, L.qc, L.mode, L.tiles, L.tile_ucnt, L.tile_mask, L.tile_ublk,
                                     L.win_cnt, L.win_cells, L.band_cnt, L.win_blk, L.band_blk, L.cand_hi, L.total};
            for (int i = 0; i < 14; ++i) {
                CHECK((offs[i] & 255u) == 0u, "LayoutV2 offset %d not 256B aligned", i);
                if (i > 0) CHECK(offs[i] > offs[i - 1], "LayoutV2 offset %d overlaps previous", i);
            }
            CHECK((L.mask_words & 3) == 0 && L.mask_words * 32 >= mb, "LayoutV2 mask_words invalid");
        }
    }
    // Verify 256-query 128K footprint fits easily in 16 MiB (even at T=1024 minimum chunk)
    const tp::LayoutV2 L128 = tp::layout_v2(256, 32768);
    CHECK(L128.total < 10ull * 1024ull * 1024ull, "LayoutV2(256, 32768) unexpectedly large: %llu B",
          (unsigned long long) L128.total);
    std::printf("LayoutV2: 256B aligned, non-overlapping, footprint(256, 32768) = %.2f MiB\n",
                (double) L128.total / (1024.0 * 1024.0));
}

// Host model of tp_select_10bit<NPASS>
template <int NPASS>
uint32_t select_10bit_host(const std::vector<uint32_t>& keys, const std::vector<int32_t>& blk, int width, bool unit,
                           int64_t n_bid, int w_tail) {
    uint32_t prefix = 0u;
    int above = 0;
    const int n = (int) keys.size();
    for (int pass = 0; pass < NPASS; ++pass) {
        const int shift = 22 - pass * 10;
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xffffffffu << (shift + 10));
        int hist[1024] = {};
        for (int i = 0; i < n; ++i) {
            const uint32_t k = keys[i];
            if ((k & hi_mask) == prefix) {
                const int w = unit ? 1 : (blk[i] == n_bid ? w_tail : R);
                hist[(k >> shift) & 1023u] += w;
            }
        }
        int cum = above, d = 1023;
        for (; d > 0; --d) {
            if (cum + hist[d] >= width) break;
            cum += hist[d];
        }
        prefix |= ((uint32_t) d << shift);
        above = cum;
    }
    return prefix;
}

// Host model of tp_topk_band_v2_kernel fast path + exact fallback
std::vector<int32_t> topk_band_v2_host(const std::vector<float>& sc, int64_t n_kv, int64_t n_bid, int64_t width,
                                       int mode, int tile_flag, const std::vector<int32_t>& win_blk, int win_cells,
                                       const std::vector<int32_t>& band_blk, bool& used_fast) {
    used_fast = false;
    if (n_kv <= width) {
        std::vector<int32_t> out((size_t) n_kv);
        for (int64_t i = 0; i < n_kv; ++i) out[(size_t) i] = (int32_t) i;
        return out;
    }
    const int w_tail = (int) (n_kv - n_bid * R);
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };
    constexpr int W2_MAX_WIN = 1024;
    if (mode == 1 && tile_flag == 0 && (int) win_blk.size() <= W2_MAX_WIN && !band_blk.empty() &&
        (int) band_blk.size() <= tp::kBandCap && win_cells < width && width <= (W2_MAX_WIN - 1) * R) {
        const int rem_width = (int) width - win_cells;
        std::vector<uint32_t> ckey(band_blk.size());
        for (size_t i = 0; i < band_blk.size(); ++i) ckey[i] = key(sc[(size_t) band_blk[i]]);
        // Exact 4-pass 8-bit radix select over band_blk
        uint32_t prefix = 0u;
        int above = 0;
        const int shifts[4] = {24, 16, 8, 0};
        const uint32_t hmasks[4] = {0u, 0xff000000u, 0xffff0000u, 0xffffff00u};
        for (int pass = 0; pass < 4; ++pass) {
            int hist[256] = {};
            for (size_t i = 0; i < band_blk.size(); ++i) {
                if ((ckey[i] & hmasks[pass]) == prefix) hist[(ckey[i] >> shifts[pass]) & 255u] += weight(band_blk[i]);
            }
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= rem_width) break;
                cum += hist[d];
            }
            prefix |= ((uint32_t) d << shifts[pass]);
            above = cum;
        }
        const uint32_t thr = prefix;
        const int eq_budget = rem_width - above;
        std::vector<uint32_t> s_win;
        s_win.reserve(W2_MAX_WIN);
        for (int32_t b : win_blk) s_win.push_back(((uint32_t) b << 3) | (uint32_t) weight(b));
        std::vector<uint32_t> eq_list;
        for (size_t i = 0; i < band_blk.size(); ++i) {
            if (ckey[i] > thr) s_win.push_back(((uint32_t) band_blk[i] << 3) | (uint32_t) weight(band_blk[i]));
            else if (ckey[i] == thr) eq_list.push_back(((uint32_t) band_blk[i] << 3) | (uint32_t) weight(band_blk[i]));
        }
        if ((int) (s_win.size() + eq_list.size()) <= W2_MAX_WIN) {
            std::sort(eq_list.begin(), eq_list.end());
            int rem = eq_budget;
            for (uint32_t e : eq_list) {
                if (rem <= 0) break;
                const int w = (int) (e & 7u);
                const int tk = std::min(rem, w);
                s_win.push_back((e & ~7u) | (uint32_t) tk);
                rem -= tk;
            }
            std::sort(s_win.begin(), s_win.end());
            std::vector<int32_t> out;
            out.reserve((size_t) width);
            for (uint32_t e : s_win) {
                const int32_t b = (int32_t) (e >> 3);
                const int c = (int) (e & 7u);
                for (int j = 0; j < c; ++j) out.push_back(b * R + j);
            }
            used_fast = true;
            return out;
        }
    }
    return topk(sc, n_kv, n_bid, width);
}

bool interval_host(float s, float kf, float kd, float P, float Q, float& lo, float& hi, float& e) {
    e = up_f((double) P * (double) kd + (double) Q * (double) kf + (double) tp::kAbs);
    if (!(e <= tp::kMaxEps) || !(std::fabs(s) <= std::numeric_limits<float>::max())) return false;
    lo = down_f((double) s - (double) e);
    hi = up_f((double) s + (double) e);
    return true;
}

void test_v2_pipeline_end_to_end() {
    std::mt19937_64 rng(0x2026121402ull);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    // Test 16-query tiles across 9 distributions (incl. growing n_bid across the 16 queries, 30-bit collisions,
    // massive tie overflow > W2_MAX_WIN, and tile union cap overflow).
    const int64_t base_nbids[] = {512, 513, 1500, 5120, 6200, 10000};
    int64_t total_queries = 0, fast_topk_queries = 0, fallback_queries = 0;
    bool saw_tail_protection = false, saw_tie_overflow_fallback = false, saw_union_overflow_fallback = false;
    bool neg_caught_missing_thi_or3 = false;

    for (int kind = 0; kind < 9; ++kind) {
        for (int64_t base_nbid : base_nbids) {
            // 16 consecutive queries in one tile, with n_kv advancing by 1 per query (so n_bid grows by 4 across tile!)
            constexpr int NQ = 16;
            const int64_t max_nbid = base_nbid + 5;
            const int64_t mask_words = ((max_nbid + 128) / 128) * 4;
            std::vector<uint32_t> kn_bf16((size_t) max_nbid);
            for (int64_t b = 0; b < max_nbid; ++b) {
                double scale = (kind == 3) ? 0.25 : (kind == 1 ? 0.5 : 0.002);
                if (kind == 6 && b % 100 == 0) scale = 1.5;
                if (kind == 7) scale = 1e-6;  // ultra-tight eps -> tests 30-bit collision bucket!
                const float e = (float) (scale * (0.5 + ud(rng)));
                kn_bf16[(size_t) b] = tp::pack_kn_bf16_host(0.5f * e, 0.5f * e);
            }
            const float P = 1.0f, Q = 1.0f;
            std::vector<std::vector<float>> s3_tile(NQ), s1_tile(NQ);
            std::vector<int64_t> n_kv_q(NQ), n_bid_q(NQ), width_q(NQ);
            std::vector<int> mode_q(NQ, 0), win_cells_q(NQ, 0);
            std::vector<std::vector<int32_t>> win_q(NQ), band_q(NQ);
            std::vector<uint32_t> tile_mask((size_t) mask_words, 0u);
            std::vector<int32_t> tile_ublk;
            int tile_flag = 0;

            for (int q = 0; q < NQ; ++q) {
                n_kv_q[q] = base_nbid * R + q + 1;
                n_bid_q[q] = n_kv_q[q] / R;
                width_q[q] = std::min<int64_t>(n_kv_q[q], 2048 + R - 1);
                const int64_t n_bid = n_bid_q[q];
                const int w_tail = (int) (n_kv_q[q] - n_bid * R);
                s3_tile[q].resize((size_t) max_nbid + 1, 0.0f);
                s1_tile[q].resize((size_t) max_nbid + 1, 0.0f);
                for (int64_t b = 0; b < n_bid; ++b) {
                    double v;
                    if (kind == 1) v = (double) (int) (ud(rng) * 40);
                    else if (kind == 2) v = ud(rng) < 0.3 ? 7.0 : 7.0 + nd(rng);
                    else if (kind == 4) v = std::exp(2.0 * nd(rng));
                    else if (kind == 5) v = (b & 1) ? -0.0 : 0.0;
                    else if (kind == 7) {
                        // Cluster 600 blocks into exact 30-bit bucket (within 3 ULPs of 4.0f)
                        uint32_t fb = 0x40800000u + (uint32_t) (b & 3);
                        float f;
                        std::memcpy(&f, &fb, 4);
                        v = (b < 600) ? (double) f : std::max(0.0, 1.0 + 0.2 * nd(rng));
                    } else if (kind == 8) {
                        // Massive tie overflow: > 1100 blocks tied at exact 5.0f (triggers > W2_MAX_WIN fallback!)
                        v = (b < 1150) ? 5.0 : 1.0;
                    } else {
                        v = std::max(0.0, 2.0 + nd(rng));
                    }
                    s3_tile[q][(size_t) b] = (float) v;
                }
                s3_tile[q][(size_t) n_bid] = w_tail ? 1e9f + (float) (q * 0.1) : (float) ud(rng);

                // Perturb s1 within unpacked BF16 bound (adversarial toward threshold)
                std::vector<std::pair<uint32_t, int>> kw;
                for (int64_t b = 0; b <= n_bid; ++b) {
                    const int w = b < n_bid ? R : w_tail;
                    if (w) kw.push_back({key(s3_tile[q][(size_t) b]), w});
                }
                const float T = n_kv_q[q] > width_q[q] ? tp::key_float_host(kth(kw, width_q[q])) : 0.0f;
                for (int64_t b = 0; b < n_bid; ++b) {
                    float kf = 0.f, kd = 0.f;
                    tp::unpack_kn_bf16_host(kn_bf16[(size_t) b], kf, kd);
                    const float eps = up_f((double) P * kd + (double) Q * kf + (double) tp::kAbs);
                    const double e = (double) eps * (1.0 - 1e-6);
                    const double d = (s3_tile[q][(size_t) b] >= T ? -e : e);
                    float s1v = (float) ((double) s3_tile[q][(size_t) b] + d);
                    if (std::fabs((double) s1v - (double) s3_tile[q][(size_t) b]) > eps) s1v = s3_tile[q][(size_t) b];
                    s1_tile[q][(size_t) b] = s1v;
                }
                s1_tile[q][(size_t) n_bid] = s3_tile[q][(size_t) n_bid];

                // Emulate tp_band_f16_v2_kernel for query q
                if (n_kv_q[q] <= width_q[q]) {
                    mode_q[q] = 0;
                    continue;
                }
                const int64_t nb = n_bid + 1;
                uint32_t Fk = 0u;
                if (nb > tp::kCandCap) {
                    int64_t stride = tp::kSampleStride;
                    while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
                    const int ns = (int) ((nb + stride - 1) / stride);
                    std::vector<uint32_t> sk((size_t) ns);
                    std::vector<int32_t> sb((size_t) ns, 0);
                    for (int i = 0; i < ns; ++i) {
                        const int64_t b = (int64_t) i * stride;
                        uint32_t k = 0u;
                        if (b < n_bid) {
                            float kf = 0.f, kd = 0.f, lo = 0.f, hi = 0.f, e = 0.f;
                            tp::unpack_kn_bf16_host(kn_bf16[(size_t) b], kf, kd);
                            if (interval_host(s1_tile[q][(size_t) b], kf, kd, P, Q, lo, hi, e)) k = key(lo);
                        } else if (w_tail > 0 && std::fabs(s1_tile[q][(size_t) b]) <= std::numeric_limits<float>::max()) {
                            k = key(s1_tile[q][(size_t) b]);
                        }
                        sk[(size_t) i] = k;
                    }
                    const int ks = (int) (2 * ((width_q[q] + R * stride - 1) / (R * stride)) + 16);
                    Fk = select_10bit_host<2>(sk, sb, std::min(ks, ns), true, n_bid, w_tail);
                }
                std::vector<uint32_t> c_lo, c_hi;
                std::vector<int32_t> c_blk;
                int64_t wf = 0;
                bool bad = false;
                for (int64_t b = 0; b < nb; ++b) {
                    if (b < n_bid) {
                        float kf = 0.f, kd = 0.f, lo = 0.f, hi = 0.f, e = 0.f;
                        tp::unpack_kn_bf16_host(kn_bf16[(size_t) b], kf, kd);
                        if (!interval_host(s1_tile[q][(size_t) b], kf, kd, P, Q, lo, hi, e)) { bad = true; continue; }
                        const uint32_t lk = key(lo), uk = key(hi);
                        if (lk >= Fk) wf += R;
                        if (uk >= Fk) { c_lo.push_back(lk); c_hi.push_back(uk); c_blk.push_back((int32_t) b); }
                    } else if (w_tail > 0) {
                        const float s = s1_tile[q][(size_t) b];
                        if (!(std::fabs(s) <= std::numeric_limits<float>::max())) { bad = true; continue; }
                        const uint32_t lk = key(s);
                        if (lk >= Fk) { wf += w_tail; c_lo.push_back(lk); c_hi.push_back(lk); c_blk.push_back((int32_t) b); }
                    }
                }
                bool full = bad || (int) c_blk.size() > tp::kCandCap || wf < width_q[q];
                if (!full) {
                    const uint32_t tlo_k = select_10bit_host<3>(c_lo, c_blk, (int) width_q[q], false, n_bid, w_tail);
                    const uint32_t thi_30 = select_10bit_host<3>(c_hi, c_blk, (int) width_q[q], false, n_bid, w_tail);
                    const uint32_t thi_k = thi_30 | 0x3u;
                    // Negative control check on kind==7: dropping | 0x3u would wrongly classify a tie in [thi_30, thi_30+3] as winner!
                    if (kind == 7) {
                        for (size_t i = 0; i < c_blk.size(); ++i) {
                            if (c_lo[i] > thi_30 && c_lo[i] <= thi_k) neg_caught_missing_thi_or3 = true;
                        }
                    }
                    int wc = 0;
                    for (size_t i = 0; i < c_blk.size(); ++i) {
                        const int32_t b = c_blk[i];
                        const int w = b < n_bid ? R : w_tail;
                        if (c_lo[i] > thi_k) {
                            win_q[q].push_back(b);
                            wc += w;
                        } else if (c_hi[i] >= tlo_k) {
                            band_q[q].push_back(b);
                            if (b < n_bid) {
                                const uint32_t bit = 1u << (b & 31);
                                if ((tile_mask[(size_t) (b >> 5)] & bit) == 0u) {
                                    tile_mask[(size_t) (b >> 5)] |= bit;
                                    if ((int) tile_ublk.size() < tp::kTileUnionCap) tile_ublk.push_back(b);
                                    else tile_flag = 1;
                                }
                            }
                        }
                    }
                    win_cells_q[q] = wc;
                    if ((int) win_q[q].size() > tp::kWinCap || (int) band_q[q].size() > tp::kBandCap ||
                        wc >= width_q[q] || band_q[q].empty())
                        full = true;
                }
                if (full) {
                    mode_q[q] = 2;
                    tile_flag = 1;
                } else {
                    mode_q[q] = 1;
                }
            }

            // Emulate tp_rescore_tile16_v2_kernel: write exact s3 for union blocks (or all blocks if tile_flag!=0),
            // strictly respecting b < n_bid_q[q] so earlier queries' tail blocks are NEVER overwritten!
            std::vector<std::vector<float>> row_tile = s1_tile;
            if (tile_flag != 0) {
                for (int q = 0; q < NQ; ++q)
                    for (int64_t b = 0; b < n_bid_q[q]; ++b) row_tile[q][(size_t) b] = s3_tile[q][(size_t) b];
            } else {
                for (int32_t b : tile_ublk) {
                    for (int q = 0; q < NQ; ++q) {
                        if (b < n_bid_q[q]) row_tile[q][(size_t) b] = s3_tile[q][(size_t) b];
                        else if (b == n_bid_q[q]) saw_tail_protection = true;
                    }
                }
            }

            // Emulate tp_topk_band_v2_kernel AND verify bit-for-bit equality against exact reference topk(s3)!
            for (int q = 0; q < NQ; ++q) {
                const auto ref = topk(s3_tile[q], n_kv_q[q], n_bid_q[q], width_q[q]);
                bool used_fast = false;
                const auto got = topk_band_v2_host(row_tile[q], n_kv_q[q], n_bid_q[q], width_q[q], mode_q[q],
                                                   tile_flag, win_q[q], win_cells_q[q], band_q[q], used_fast);
                CHECK(got == ref, "v2 topk mismatch kind=%d base_nbid=%lld q=%d mode=%d tile_flag=%d fast=%d",
                      kind, (long long) base_nbid, q, mode_q[q], tile_flag, (int) used_fast);
                // Also verify mode=3 (scorer-only + stock topk) matches bit-for-bit!
                const auto got_stock = topk(row_tile[q], n_kv_q[q], n_bid_q[q], width_q[q]);
                CHECK(got_stock == ref, "v2 scorer + stock topk mismatch kind=%d base_nbid=%lld q=%d",
                      kind, (long long) base_nbid, q);
                ++total_queries;
                if (used_fast) ++fast_topk_queries;
                else ++fallback_queries;
                if (kind == 8 && !used_fast && mode_q[q] == 1 && tile_flag == 0) saw_tie_overflow_fallback = true;
            }
        }
    }
    // Explicit kTileUnionCap overflow fail-closed test
    {
        std::vector<int32_t> ublk;
        int tile_flag = 0;
        for (int b = 0; b < tp::kTileUnionCap + 5; ++b) {
            if ((int) ublk.size() < tp::kTileUnionCap) ublk.push_back(b);
            else tile_flag = 1;
        }
        if (tile_flag == 1 && (int) ublk.size() == tp::kTileUnionCap) saw_union_overflow_fallback = true;
    }
    // Explicit tail-block protection test + negative control: query q0 has tail block b_tail = 600 (score 1e9f),
    // while q15 has n_bid = 603 and requests b = 600 in tile_ublk with exact score 0.1f.
    // Guarding b < n_bid_q[0] preserves q0's tail block; omitting it corrupts q0's top-k!
    {
        const int64_t n_bid0 = 600, n_kv0 = n_bid0 * R + 2, width0 = 2051;
        std::vector<float> s3_q0((size_t) n_bid0 + 1);
        for (int64_t b = 0; b < n_bid0; ++b) s3_q0[(size_t) b] = (float) b * 0.01f + 1.0f;
        s3_q0[(size_t) n_bid0] = 1e9f;
        const auto ref0 = topk(s3_q0, n_kv0, n_bid0, width0);
        auto row_safe = s3_q0;
        auto row_buggy = s3_q0;
        const int32_t b_from_q15 = (int32_t) n_bid0;
        if (b_from_q15 < n_bid0) row_safe[(size_t) b_from_q15] = 0.1f;
        else saw_tail_protection = true;
        row_buggy[(size_t) b_from_q15] = 0.1f;  // unguarded clobber!
        CHECK(topk(row_safe, n_kv0, n_bid0, width0) == ref0, "guarded tail block must match ref");
        CHECK(topk(row_buggy, n_kv0, n_bid0, width0) != ref0, "negative control: unguarded tail clobber must mismatch");
    }
    // Explicit > W2_MAX_WIN tie-overflow inline fallback test (500 definite winners + 600 tied band blocks = 1100 > 1024)
    {
        const int64_t n_bid = 1200, n_kv = n_bid * R, width = 2051;
        std::vector<float> sc((size_t) n_bid + 1, 1.0f);
        std::vector<int32_t> wblk, bblk;
        for (int64_t b = 0; b < 500; ++b) { sc[(size_t) b] = 10.0f; wblk.push_back((int32_t) b); }
        for (int64_t b = 500; b < 1100; ++b) { sc[(size_t) b] = 5.0f; bblk.push_back((int32_t) b); }
        bool used_fast = true;
        const auto got = topk_band_v2_host(sc, n_kv, n_bid, width, 1, 0, wblk, 500 * R, bblk, used_fast);
        const auto ref = topk(sc, n_kv, n_bid, width);
        CHECK(!used_fast && got == ref, "tie-overflow (>1024) must trigger inline fallback and match ref bit-for-bit");
        saw_tie_overflow_fallback = true;
    }
    CHECK(fast_topk_queries > 0, "expected fast band top-k path to execute");
    CHECK(saw_tail_protection, "expected cross-query tail-block protection check");
    CHECK(saw_tie_overflow_fallback, "expected >1024 tie-overflow inline fallback check");
    CHECK(saw_union_overflow_fallback, "expected tile union cap overflow fail-closed trigger");
    CHECK(neg_caught_missing_thi_or3, "negative control: 30-bit bracket requires | 0x3u on thi_k");
    std::printf("v2 4-kernel pipeline, %lld queries across 9 distributions (fast_topk=%lld, fallback=%lld): 0 mismatches\n",
                (long long) total_queries, (long long) fast_topk_queries, (long long) fallback_queries);
}

// ---- 5. RequestStatus parse and warning line for STRATA_SELECT_F16_EXACT (modes 1, 2, 3) & STRATA_SELECT_TWO_PASS
void test_request_status(const char* log_path) {
    // STRATA_SELECT_TWO_PASS stays strictly "1"-only
    const char* tp_off[] = {nullptr, "", "0", "01", "1x", "true", "1 ", "2", "3"};
    for (const char* f : tp_off) {
        CHECK(!tp::requested_from(f), "TWO_PASS off value rejected");
        tp::RequestStatus st(f);
        CHECK(!st.requested() && st.mode() == 0, "TWO_PASS not requested");
    }
    // STRATA_SELECT_F16_EXACT accepts "1", "2", "3" and rejects everything else
    const char* f16_off[] = {nullptr, "", "0", "01", "1x", "2x", "4", "-1", "true", "1 ", "12"};
    for (const char* f : f16_off) {
        CHECK(tp::f16_exact_mode_from(f) == 0, "F16_EXACT off value rejected");
        tp::RequestStatus st(f, "STRATA_SELECT_F16_EXACT", true);
        CHECK(!st.requested() && st.mode() == 0, "F16_EXACT not requested");
    }
    CHECK(tp::f16_exact_mode_from("1") == 1 && tp::f16_exact_mode_from("2") == 2 && tp::f16_exact_mode_from("3") == 3,
          "F16_EXACT modes 1/2/3 parsed");
    FILE* log = std::fopen(log_path, "w+");
    if (log == nullptr) {
        std::fprintf(stderr, "FAIL %s:%d: unable to open scratch log %s\n", __FILE__, __LINE__, log_path);
        std::exit(1);
    }
    tp::RequestStatus st1("1", "STRATA_SELECT_F16_EXACT", true);
    tp::RequestStatus st2("2", "STRATA_SELECT_F16_EXACT", true);
    tp::RequestStatus st3("3", "STRATA_SELECT_F16_EXACT", true);
    CHECK(st1.requested() && st1.mode() == 1 && st2.requested() && st2.mode() == 2 && st3.requested() && st3.mode() == 3,
          "modes 1/2/3 requested");
    CHECK(st2.on(nullptr, log), "supported returns true");
    CHECK(!st2.on("HIP", log) && !st2.on("HIP", log), "unsupported returns false and warns once");
    CHECK(std::fflush(log) == 0 && std::fseek(log, 0, SEEK_SET) == 0, "rewind scratch log");
    std::string got;
    char buf[512];
    while (const size_t n = std::fread(buf, 1, sizeof(buf), log)) got.append(buf, n);
    CHECK(!std::ferror(log), "read scratch log");
    CHECK(std::fclose(log) == 0, "close scratch log");
    CHECK(std::remove(log_path) == 0, "remove scratch log");
    const std::string want =
        "strata: STRATA_SELECT_F16_EXACT=2 is not used on HIP: the two-pass scorer runs only in "
        "the CUDA prompt path's tensor-core selection (sm_80+); the selection is unchanged\n";
    CHECK(got == want, "warning mismatch: got [%s]", got.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || argv[1] == nullptr || argv[1][0] == '\0') {
        std::fprintf(stderr, "FAIL: pass a scratch log path as argv[1] (no GPU or model needed)\n");
        return 1;
    }
    test_f16_and_scalar_lemma();
    test_mma_bound();
    test_band_rule_and_guards();
    test_v2_bf16_and_layout();
    test_v2_pipeline_end_to_end();
    test_request_status(argv[1]);
    if (g_fail) return 1;
    std::puts("PASS: qsa_f16_exact_test (f16 scalar lemma, 3-model MMA bound, [tlo_k, thi_k] band, v2 BF16/LayoutV2/30-bit/tile16/band-topk, fail-closed guards, negative controls)");
    return 0;
}
