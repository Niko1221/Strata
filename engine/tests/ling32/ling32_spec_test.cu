// tests/ling32/ling32_spec_test.cu - the on-GPU speculative accept / rejection-sampling kernel (spec_accept) against the exact distribution of the sampler it must reproduce.
//
// A synthetic "language model" over 12 tokens: row 0 = P0, row 1 = P1[token 1], row 2 = P2[token 1][token 2] (random distributions, top-k 5 truncation and top-p 0.95 at
// temperature 0.6 like the real defaults).  A drafter with different distributions q1, q2 (also truncated) proposes d1, d2 (sampled on the host from q).  Each trial launches the
// kernel once.  By the rejection-sampling theorem, for every position j the token t_j, GIVEN the previous committed tokens and that token j is committed, follows the target row
// exactly; the test measures KL(empirical || target) for
//   j = 1 over all trials, j = 2 over the trials with an accepted d1 (per t1), j = 3 over the trials with accepted d1, d2 (per (t1, t2)),
// and the acceptance probability of d1 against min(1, p/q) summed.  Threshold 0.002 (the P3 gate), the sampling-noise floor is printed.
// Also a greedy check (temp 0): accepted length and bonus against a host evaluation.
#include "ling32_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::ling32;

namespace {
constexpr int V = 12, K = 5;
int g_fail = 0;
void check(bool ok, const char* what, double v = 0) {
    std::printf("  %-100s %s  (%.3g)\n", what, ok ? "ok" : "FAIL", v);
    if (!ok) ++g_fail;
}

struct Dist { std::vector<float> logit; };   // V logits
std::mt19937_64 rng(2026);
Dist rand_dist(float scale) { Dist d; d.logit.resize(V); for (auto& l : d.logit) l = std::normal_distribution<float>(0, scale)(rng); return d; }

// the sampler's definition: top-k (sorted, ties by index), softmax(/T), top-p cut, renormalise -> (tokens, probs)
void trunc(const Dist& d, float T, float top_p, int k, std::vector<int>& tok, std::vector<float>& vals, std::vector<double>& pr) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return d.logit[a] > d.logit[b]; });
    tok.assign(idx.begin(), idx.begin() + k);
    vals.resize(k);
    for (int i = 0; i < k; ++i) vals[i] = d.logit[tok[i]];
    std::vector<double> p(k);
    double z = 0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp((vals[i] - vals[0]) / T); z += p[i]; }
    double acc = 0;
    int cut = k;
    for (int i = 0; i < k; ++i) { acc += p[i] / z; if (acc >= top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += p[i];
    pr.assign(V, 0.0);
    for (int i = 0; i < cut; ++i) pr[tok[i]] = p[i] / zc;
}

double kl(const std::vector<double>& emp, const std::vector<double>& p) {   // KL(emp || p), p > 0 where emp > 0
    double s = 0;
    for (size_t i = 0; i < emp.size(); ++i) if (emp[i] > 0) s += emp[i] * std::log(emp[i] / std::max(1e-300, p[i]));
    return s;
}
}  // namespace

int main() {
    const float T = 0.6f, TOPP = 0.95f;
    const int Kt = K;
    // distributions
    Dist P0 = rand_dist(0.6f);
    std::vector<Dist> P1(V), Q1(V);
    for (auto& d : P1) d = rand_dist(0.6f);
    std::vector<std::vector<Dist>> P2(V, std::vector<Dist>(V));
    for (auto& r : P2) for (auto& d : r) d = rand_dist(0.6f);
    // the drafter's distributions: the target's logits plus noise (a decent but imperfect drafter), so that acceptance is partial
    auto noisy = [&](const Dist& d) { Dist q = d; for (auto& l : q.logit) l += std::normal_distribution<float>(0, 0.35f)(rng); return q; };
    Dist Qa = noisy(P0), Qb[V];
    for (int i = 0; i < V; ++i) Qb[i] = noisy(P1[i]);
    // the drafter's q is the truncation with top-k 6 (wider than the target's 5: some mass outside p's support)
    const int Kq = 6;

    SpecCfgDev hc{};
    hc.temp = T; hc.top_p = TOPP; hc.top_k = Kt; hc.block = 2; hc.seed = 99;
    SpecCfgDev* d_cfg;
    cudaMalloc(reinterpret_cast<void**>(&d_cfg), sizeof hc);
    cudaMemcpy(d_cfg, &hc, sizeof hc, cudaMemcpyHostToDevice);
    SpecDevState hs{};
    SpecDevState* d_st;
    cudaMalloc(reinterpret_cast<void**>(&d_st), sizeof hs);
    cudaMemcpy(d_st, &hs, sizeof hs, cudaMemcpyHostToDevice);
    const int N = 3;
    float *d_tv, *d_qp;
    int *d_ti, *d_ids, *d_qt, *d_qn;
    cudaMalloc(reinterpret_cast<void**>(&d_tv), N * Kt * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_ti), N * Kt * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_ids), 16 * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_qt), 2 * 64 * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_qp), 2 * 64 * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_qn), 2 * 4);

    // pre-compute truncated distributions
    std::vector<int> tk;
    std::vector<float> vl;
    std::vector<double> p0, pq;
    trunc(P0, T, TOPP, Kt, tk, vl, p0);
    const long TRIALS = 600000;
    std::vector<double> c1(V, 0), acc_d1(V, 0);
    std::map<int, std::vector<double>> c2;                 // t1 -> counts of t2 (a >= 1)
    std::map<int, long> n2;
    std::map<int, std::vector<double>> c3;                 // t1 * V + t2 -> counts of t3 (a >= 2)
    std::map<int, long> n3;
    std::vector<double> pq1;
    long n_acc1 = 0;
    for (long it = 0; it < TRIALS; ++it) {
        // drafter: q1 over d1, then q2 given d1
        std::vector<int> qt1, qt2;
        std::vector<float> qv1, qv2;
        std::vector<double> qp1, qp2;
        trunc(Qa, T, TOPP, Kq, qt1, qv1, qp1);
        auto sample = [&](const std::vector<double>& p) { double u = std::uniform_real_distribution<double>(0, 1)(rng), a = 0; for (int i = 0; i < V; ++i) { a += p[i]; if (u < a) return i; } return V - 1; };
        const int d1 = sample(qp1);
        trunc(Qb[d1], T, TOPP, Kq, qt2, qv2, qp2);
        const int d2 = sample(qp2);
        // target rows (given the drafts, as the model would produce them)
        std::vector<float> tv(N * Kt);
        std::vector<int> ti(N * Kt);
        std::vector<double> pp;
        std::vector<int> tt;
        std::vector<float> vv;
        const Dist* rows[3] = {&P0, &P1[d1], &P2[d1][d2]};
        for (int r = 0; r < N; ++r) {
            trunc(*rows[r], T, TOPP, Kt, tt, vv, pp);
            for (int i = 0; i < Kt; ++i) { tv[r * Kt + i] = vv[i]; ti[r * Kt + i] = tt[i]; }
        }
        std::vector<int> qtok(2 * 64, 0), qn(2);
        std::vector<float> qprob(2 * 64, 0);
        auto put = [&](int slot, const std::vector<int>& tk2, const std::vector<double>& p) { int n = 0; for (int i = 0; i < (int)tk2.size(); ++i) if (p[tk2[i]] > 0) { qtok[slot * 64 + n] = tk2[i]; qprob[slot * 64 + n] = static_cast<float>(p[tk2[i]]); ++n; } qn[slot] = n; };
        put(0, qt1, qp1);
        put(1, qt2, qp2);
        int ids[16] = {0, d1, d2};
        cudaMemcpy(d_tv, tv.data(), tv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ti, ti.data(), ti.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, ids, sizeof ids, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qt, qtok.data(), qtok.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qp, qprob.data(), qprob.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qn, qn.data(), 8, cudaMemcpyHostToDevice);
        strata::ling32::gpu::spec_accept(d_cfg, d_st, d_tv, d_ti, Kt, N, d_ids, d_qt, d_qp, d_qn, nullptr);
        int out[16];
        cudaMemcpy(out, d_st, sizeof out, cudaMemcpyDeviceToHost);
        const int a = out[0];
        const int t1 = out[1];
        c1[t1] += 1;
        if (a >= 1) {
            ++n_acc1;
            acc_d1[d1] += 1;
            auto& v = c2[t1];
            if (v.empty()) v.assign(V, 0);
            v[out[2]] += 1;
            n2[t1]++;
            if (a >= 2) {
                auto& w = c3[t1 * V + out[2]];
                if (w.empty()) w.assign(V, 0);
                w[out[3]] += 1;
                n3[t1 * V + out[2]]++;
            }
        }
    }
    // j = 1
    std::vector<double> e1(V);
    for (int i = 0; i < V; ++i) e1[i] = c1[i] / TRIALS;
    const double kl1 = kl(e1, p0);
    // the noise floor of an exact sampler of this size: (support - 1) / (2 N)
    const double floor1 = (K - 1) / (2.0 * TRIALS);
    std::printf("tokens over %ld trials: KL(first committed token || target P0) = %.2e (sampling-noise floor ~ %.1e)\n", TRIALS, kl1, floor1);
    check(kl1 < 0.002, "j = 1: first committed token follows the target distribution, KL < 0.002", kl1);
    // j = 2, j = 3: KL weighted over the conditioning contexts
    double kl2 = 0, w2 = 0, kl3 = 0, w3 = 0;
    for (auto& [t1, v] : c2) {
        std::vector<double> e(V);
        for (int i = 0; i < V; ++i) e[i] = v[i] / n2[t1];
        std::vector<int> t_;
        std::vector<float> v_;
        std::vector<double> p_;
        // t2 | t1 accepted: row P1[t1] (the model's row after d1 = t1)
        trunc(P1[t1], T, TOPP, Kt, t_, v_, p_);
        kl2 += n2[t1] * kl(e, p_);
        w2 += n2[t1];
    }
    for (auto& [key, v] : c3) {
        if (n3[key] < 2000) continue;
        const int t1 = key / V, t2 = key % V;
        std::vector<double> e(V);
        for (int i = 0; i < V; ++i) e[i] = v[i] / n3[key];
        std::vector<int> t_;
        std::vector<float> v_;
        std::vector<double> p_;
        trunc(P2[t1][t2], T, TOPP, Kt, t_, v_, p_);
        kl3 += n3[key] * kl(e, p_);
        w3 += n3[key];
    }
    kl2 /= std::max(1.0, w2);
    kl3 /= std::max(1.0, w3);
    std::printf("second token given an accepted first draft: %.0f trials, weighted KL %.2e;  third given two accepted: %.0f trials, KL %.2e\n", w2, kl2, w3, kl3);
    check(kl2 < 0.002, "j = 2: token after an accepted draft follows the model's next row, KL < 0.002", kl2);
    check(w3 < 20000 || kl3 < 0.002, "j = 3: token after two accepted drafts follows the model's next row, KL < 0.002", kl3);
    // acceptance probability of d1: P(accept) = sum_x min(p0(x), q1(x))
    {
        std::vector<int> qt1;
        std::vector<float> qv1;
        std::vector<double> qp1;
        trunc(Qa, T, TOPP, Kq, qt1, qv1, qp1);
        double want = 0;
        for (int i = 0; i < V; ++i) want += std::min(p0[i], qp1[i]);
        const double got = static_cast<double>(n_acc1) / TRIALS;
        std::printf("P(first draft accepted) = %.4f, theory sum_x min(p, q) = %.4f\n", got, want);
        check(std::fabs(got - want) < 3.0 * std::sqrt(want * (1 - want) / TRIALS) + 1e-3, "acceptance rate of the first draft equals sum_x min(p, q)", got - want);
    }
    // greedy
    {
        hc.temp = 0.0f;
        cudaMemcpy(d_cfg, &hc, sizeof hc, cudaMemcpyHostToDevice);
        bool ok = true;
        std::mt19937 r2(3);
        for (int it = 0; it < 2000 && ok; ++it) {
            std::vector<float> tv(N * 1);
            std::vector<int> ti(N), ids(16, 0);
            for (int r = 0; r < N; ++r) { ti[r] = r2() % V; tv[r] = 1.0f; }
            ids[1] = (r2() % 3 == 0) ? ti[0] : static_cast<int>(r2() % V);
            ids[2] = (r2() % 3 == 0) ? ti[1] : static_cast<int>(r2() % V);
            cudaMemcpy(d_tv, tv.data(), N * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ti, ti.data(), N * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ids, ids.data(), 64, cudaMemcpyHostToDevice);
            strata::ling32::gpu::spec_accept(d_cfg, d_st, d_tv, d_ti, 1, N, d_ids, d_qt, d_qp, d_qn, nullptr);
            int out[16];
            cudaMemcpy(out, d_st, sizeof out, cudaMemcpyDeviceToHost);
            int a = 0;
            while (a < N - 1 && ids[a + 1] == ti[a]) ++a;
            ok = out[0] == a && out[a + 1] == ti[a];
            for (int i = 1; i <= a; ++i) ok = ok && out[i] == ids[i];
        }
        check(ok, "greedy: accepted length = leading matches of the drafts with the target argmax; bonus = argmax of the next row (2000 random cases)");
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
