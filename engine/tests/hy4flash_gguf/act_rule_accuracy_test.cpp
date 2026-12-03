// Why rule E (own/act_format.hpp; the first draft was rule D, kept below as a comparison row): the error of a Q4_K weight row times an activation row, against the exact float64
// product (no activation quantisation = the truth), for the four activation block rules of FORMAT-SPEC.md section 6 and
// the engine's own:
//   A  half d = amax/127, id = 1/d,  q = round(x id), s = half(d * sum q)         (the CPU reference)
//   B  id = 127/amax, d = 1/id, half d, s = half(sum of the original floats)      (the pinned CUDA prompt quantiser)
//   C  as B, s = half(d * sum q)                                                    (the PR's "quantised sum")
//   D  id = 127/amax, d = amax/127 in float32, s = float sum of the original floats (the first draft of the engine's rule)
//   E  as D, s = d * (sum of the rounded integers) in float32                      (the engine's rule, act_format.hpp)
// The weights are the real Q4_K blocks of the golden vectors (q4k_gate.bin, q4k_down.bin), as 16 rows of K = 256 and two
// rows of K = 1536 (six blocks). Everything after the activation rounding is float64, so the table isolates the rule.
// Error = |dot - truth| / (sum_i |w_i x_i|), so cancellation in the truth does not blow it up; the rms of the plain
// relative error |dot - truth| / |truth| is printed too.
// Pass: for every (activation family, K), rms(E) <= 1.05 * min(rms(A), rms(B), rms(C), rms(D)).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "pgemm_ref.hpp"

#ifndef STRATA_PGEMM_VECTORS
#define STRATA_PGEMM_VECTORS "format-vectors"
#endif

using strata::hy4_flash::own::round_half_away;

struct Stored {
    double d, s;
    int q[32];
};

static Stored rule_A(const float* x) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.f ? 1.0f / d : 0.f;
    Stored r{};
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        r.q[i] = static_cast<int>(round_half_away(x[i] * id));
        sum += r.q[i];
    }
    r.d = pgref::round_half(d);
    r.s = pgref::round_half(d * static_cast<float>(sum));
    return r;
}
static Stored rule_BC(const float* x, bool quantised_sum) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const float id = amax != 0.f ? 127.0f / amax : 0.f;
    const float d = id != 0.f ? 1.0f / id : 0.f;
    Stored r{};
    int sum = 0;
    float fs = 0;
    for (int i = 0; i < 32; ++i) {
        r.q[i] = static_cast<int>(round_half_away(x[i] * id));
        sum += r.q[i];
        fs += x[i];
    }
    r.d = pgref::round_half(d);
    r.s = quantised_sum ? pgref::round_half(d * static_cast<float>(sum)) : pgref::round_half(fs);
    return r;
}
/// D (the first draft of the engine's rule, kept as a comparison row): float d, s = the float sum of the ORIGINAL values.
static Stored rule_E(const float* x);
static Stored rule_D(const float* x) {
    Stored r = rule_E(x);   // same q and d
    float s = 0.f;
    for (int i = 0; i < 32; ++i) s += x[i];
    r.s = s;
    return r;
}

/// E: the engine's rule (act_format.hpp, quantize_act_block): float d, s = d * (sum of the rounded integers) in float32.
static Stored rule_E(const float* x) {
    strata::hy4_flash::own::ActBlock b;
    strata::hy4_flash::own::quantize_act_block(x, &b);
    Stored r{};
    r.d = b.d;
    r.s = b.s;
    for (int i = 0; i < 32; ++i) r.q[i] = b.q[i];
    return r;
}

struct Acc {
    double max = 0, sum2 = 0, sum2_plain = 0;
    long n = 0;
    void add(double err, double mag, double truth) {
        const double e = err / (mag + 1e-300);
        max = std::max(max, e);
        sum2 += e * e;
        const double p = err / (std::fabs(truth) + 1e-300);
        sum2_plain += std::min(p, 1e3) * std::min(p, 1e3);
        ++n;
    }
    double rms() const { return std::sqrt(sum2 / std::max<long>(n, 1)); }
    double rms_plain() const { return std::sqrt(sum2_plain / std::max<long>(n, 1)); }
};

struct WRow {
    std::vector<double> y;          // dequantised weights (float64, exact)
    std::vector<double> dsc, mm;    // per 32-block: d*sc and dmin*m
    std::vector<int> q;             // the nibbles
};

static WRow make_row(const std::vector<const uint8_t*>& blocks) {
    WRow r;
    for (const uint8_t* b : blocks) {
        double y[256];
        pgref::dequant_block(12, b, y);
        r.y.insert(r.y.end(), y, y + 256);
        const double d = pgref::half_to_double(pgref::rd16(b)), dmin = pgref::half_to_double(pgref::rd16(b + 2));
        for (int j = 0; j < 8; ++j) {
            int s, m;
            pgref::q4k_scales(b, j, s, m);
            r.dsc.push_back(d * s);
            r.mm.push_back(dmin * m);
            const int g = j / 2, h = j % 2;
            for (int l = 0; l < 32; ++l) r.q.push_back(h == 0 ? (b[16 + 32 * g + l] & 15) : (b[16 + 32 * g + l] >> 4));
        }
    }
    return r;
}

static double dot_rule(const WRow& w, const Stored* st, int nb) {
    double v = 0;
    for (int b = 0; b < nb; ++b) {
        long isum = 0;
        for (int i = 0; i < 32; ++i) isum += static_cast<long>(w.q[b * 32 + i]) * st[b].q[i];
        v += w.dsc[b] * st[b].d * static_cast<double>(isum) - w.mm[b] * st[b].s;
    }
    return v;
}

int main() {
    const std::string dir = STRATA_PGEMM_VECTORS;
    std::vector<uint8_t> gate, down;
    if (!pgref::read_file(dir + "/q4k_gate.bin", gate) || !pgref::read_file(dir + "/q4k_down.bin", down) || gate.size() != 1152 || down.size() != 1152) {
        std::printf("act_rule_accuracy_test: cannot read the Q4_K golden vectors from %s\n", dir.c_str());
        return 1;
    }
    std::vector<WRow> rows256, rows1536;
    for (const auto* v : {&gate, &down}) {
        for (int b = 0; b < 8; ++b) rows256.push_back(make_row({v->data() + 144 * b}));
        std::vector<const uint8_t*> six;
        for (int b = 0; b < 6; ++b) six.push_back(v->data() + 144 * b);
        rows1536.push_back(make_row(six));
    }

    const char* fam_name[] = {"gaussian N(0,1)", "heavy tail t(2.5)", "offset N(3,1)", "outliers (1% x100)", "block scales lognormal"};
    std::mt19937_64 rng(20261130);
    std::normal_distribution<double> nd(0, 1);
    std::student_t_distribution<double> td(2.5);
    std::lognormal_distribution<double> ln(0, 1.5);
    std::uniform_real_distribution<double> ud(0, 1);

    auto gen = [&](int fam, int K, std::vector<float>& x) {
        x.resize(static_cast<size_t>(K));
        for (int b = 0; b < K / 32; ++b) {
            const double bs = fam == 4 ? ln(rng) : 1.0;
            for (int i = 0; i < 32; ++i) {
                double v;
                switch (fam) {
                    case 0: v = nd(rng); break;
                    case 1: v = std::max(-1000.0, std::min(1000.0, td(rng))); break;
                    case 2: v = 3.0 + nd(rng); break;
                    case 3: v = 0.5 * nd(rng) * (ud(rng) < 0.01 ? 100.0 : 1.0); break;
                    default: v = bs * nd(rng); break;
                }
                x[static_cast<size_t>(b * 32 + i)] = static_cast<float>(v);
            }
        }
    };

    // The rule the engine uses (index into the table: 0 A, 1 B, 2 C, 3 D, 4 E). Must be within 5 % of the best rms of
    // every other rule (including the candidate E) in every row.
    constexpr int kEngineRule = 4;   // E
    constexpr int kRules = 5;
    const char* rname = "ABCDE";
    int failures = 0;
    std::printf("Q4_K weights from the golden vectors; error = |dot - exact| / sum|w x|: max, rms (and rms of |dot - exact| / |exact|)\n");
    std::printf("A half d, s=half(d*sum q) | B half d, s=half(sum x) | C = B with s=half(d*sum q) | D float d, float s=sum x (act_format.hpp) | E float d, s=d*sum q (candidate)\n");
    std::printf("%-24s %5s | %-28s | %-28s | %-28s | %-28s | %-28s\n", "activation", "K", "A", "B", "C", "D", "E");
    for (int fam = 0; fam < 5; ++fam) {
        for (int K : {256, 1536}) {
            const auto& wr = K == 256 ? rows256 : rows1536;
            const int nb = K / 32;
            const int nact = K == 256 ? 3000 : 1200;
            Acc acc[kRules];
            std::vector<float> x;
            std::vector<Stored> st[kRules];
            for (int a = 0; a < nact; ++a) {
                gen(fam, K, x);
                for (int r = 0; r < kRules; ++r) st[r].assign(static_cast<size_t>(nb), Stored{});
                for (int b = 0; b < nb; ++b) {
                    st[0][b] = rule_A(&x[b * 32]);
                    st[1][b] = rule_BC(&x[b * 32], false);
                    st[2][b] = rule_BC(&x[b * 32], true);
                    st[3][b] = rule_D(&x[b * 32]);
                    st[4][b] = rule_E(&x[b * 32]);
                }
                for (const WRow& w : wr) {
                    double truth = 0, mag = 0;
                    for (int i = 0; i < K; ++i) {
                        truth += w.y[static_cast<size_t>(i)] * x[static_cast<size_t>(i)];
                        mag += std::fabs(w.y[static_cast<size_t>(i)] * x[static_cast<size_t>(i)]);
                    }
                    for (int r = 0; r < kRules; ++r) acc[r].add(std::fabs(dot_rule(w, st[r].data(), nb) - truth), mag, truth);
                }
            }
            char cell[kRules][64];
            double best_other = 1e300;
            int best = 0;
            for (int r = 0; r < kRules; ++r) {
                std::snprintf(cell[r], sizeof cell[r], "%.1e %.2e (%.1e)", acc[r].max, acc[r].rms(), acc[r].rms_plain());
                if (acc[r].rms() < acc[best].rms()) best = r;
                if (r != kEngineRule) best_other = std::min(best_other, acc[r].rms());
            }
            const bool ok = acc[kEngineRule].rms() <= best_other * 1.05;
            std::printf("%-24s %5d | %-28s | %-28s | %-28s | %-28s | %-28s %s\n", fam_name[fam], K, cell[0], cell[1], cell[2], cell[3], cell[4],
                        ok ? "" : (std::string("<-- ") + rname[kEngineRule] + " NOT BEST (best " + rname[best] + ")").c_str());
            if (!ok) ++failures;
        }
    }
    if (failures)
        std::printf("act_rule_accuracy_test: FAILED. THE ENGINE'S RULE %c IS NOT THE MOST ACCURATE in %d of 10 rows of the table\n", rname[kEngineRule], failures);
    else
        std::printf("act_rule_accuracy_test: ok (rule %c rms <= 1.05 x the best other rule in every row)\n", rname[kEngineRule]);
    return failures ? 1 : 0;
}
