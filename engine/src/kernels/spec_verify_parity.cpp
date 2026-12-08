// src/kernels/spec_verify_parity.cpp - the GPU verifier of probabilistic draft acceptance (sample_tokens_spec) against
// the host reference (include/strata/core/spec_prob.hpp), token for token.
//
// Random logits at three vocabulary sizes (one block, a few blocks, the engine's 248,320), windows of 2..8 rows,
// chains with top_k / top_p / min_p / temperature and repetition penalties over a per-row history, drafts taken from
// the row's own top tokens, outside them, and from q; q lists cut by a DIFFERENT chain than p's; n_q from 0 (every
// row a point mass) to all rows.  The host computes p the sampler's way (penalties on the raw logits, top_k with
// ties to the lowest index, top_p's cut in double, min_p in logit space, temperature), the Philox draws of the kernel
// (u_pick = pos, u_accept = pos | 1<<62, u_resid = pos | 1<<63), and judges every row with spec_verify_row /
// spec_sample.  Every out[t] must match, accepted or not.  Needs a GPU.
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using strata::core::SpecP;
using strata::core::SpecQ;
using strata::kernels::SamplerParams;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32);
        const uint32_t hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i;
        const uint32_t n2 = hi0 ^ c3 ^ 0u;
        c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

struct PList {
    std::vector<int32_t> id;
    std::vector<double> p;
    std::vector<float> pf;
};

// the sampler's chain over one row (penalties over `hist`), as sampled_reference in sampler_parity.cpp
PList chain_list(const std::vector<float>& l, const std::vector<int>& hist, const SamplerParams& p) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    const int nv = (int) l.size();
    std::vector<float> s((size_t) nv);
    for (int v = 0; v < nv; ++v) s[(size_t) v] = l[(size_t) v];
    if (p.penalty_last_n > 0) {
        std::vector<int> cnt((size_t) nv, 0);
        const int h = (int) hist.size();
        for (int i = std::max(0, h - p.penalty_last_n); i < h; ++i)
            if (hist[(size_t) i] >= 0 && hist[(size_t) i] < nv) ++cnt[(size_t) hist[(size_t) i]];
        for (int v = 0; v < nv; ++v) s[(size_t) v] = penal(s[(size_t) v], cnt[(size_t) v]);
    }
    const int k = std::min(nv, (p.top_k > 0 && p.top_k < 64) ? p.top_k : 64);
    std::vector<int> idx((size_t) nv);
    for (int i = 0; i < nv; ++i) idx[(size_t) i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return s[(size_t) a] > s[(size_t) b] || (s[(size_t) a] == s[(size_t) b] && a < b);
    });
    std::vector<float> sl((size_t) k);
    for (int i = 0; i < k; ++i) sl[(size_t) i] = s[(size_t) idx[(size_t) i]];
    int n_keep = k;
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sl[(size_t) i] - (double) sl[0]);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sl[(size_t) i] - (double) sl[0]) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sl[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sl[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = 1.0f / p.temperature;
    float smx = sl[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, sl[(size_t) i] * inv_t);
    PList L;
    double sum = 0.0;
    std::vector<double> e((size_t) n_keep);
    for (int i = 0; i < n_keep; ++i) {
        e[(size_t) i] = std::exp((double) (sl[(size_t) i] * inv_t) - (double) smx);
        sum += e[(size_t) i];
    }
    for (int i = 0; i < n_keep; ++i) {
        L.id.push_back(idx[(size_t) i]);
        L.p.push_back(e[(size_t) i] / sum);
        L.pf.push_back((float) (e[(size_t) i] / sum));
    }
    return L;
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc; (void) argv;
    std::mt19937_64 g(777);
    long long rows = 0, accepted = 0, rejected = 0, plain = 0, bad = 0, qrows_total = 0;
    const int vocabs[] = {1000, 50000, 248320};
    const int Ts[] = {2, 3, 5, 8};
    const int kMaxT = 8;
    float* d_logits = nullptr;
    int* d_out = nullptr;
    int32_t* d_hist = nullptr;
    int32_t* d_dtok = nullptr;
    int32_t* d_q = nullptr;
    check(cudaMalloc((void**) &d_logits, (size_t) kMaxT * 248320 * sizeof(float)), "malloc logits");
    check(cudaMalloc((void**) &d_out, kMaxT * sizeof(int)), "malloc out");
    check(cudaMalloc((void**) &d_hist, (size_t) kMaxT * 64 * sizeof(int32_t)), "malloc hist");
    check(cudaMalloc((void**) &d_dtok, kMaxT * sizeof(int32_t)), "malloc dtok");
    check(cudaMalloc((void**) &d_q, (size_t) kMaxT * strata::core::kSpecQStride * sizeof(int32_t)), "malloc q");
    for (int nv : vocabs) {
        for (int T : Ts) {
            for (int rep = 0; rep < 24; ++rep) {
                SamplerParams p;
                const int tk[] = {1, 5, 20, 64, 0};
                const float tp[] = {1.0f, 0.95f, 0.5f};
                const float mp[] = {0.0f, 0.05f, 0.1f};
                const float tt[] = {0.3f, 0.7f, 1.0f, 1.5f};
                p.top_k = tk[g() % 5];
                p.top_p = tp[g() % 3];
                p.min_p = mp[g() % 3];
                p.temperature = tt[g() % 4];
                p.seed = g();
                p.counter = g() % 100000;
                const bool pen = rep % 3 == 2;
                if (pen) { p.penalty_last_n = 32; p.penalty_repeat = 1.2f; p.penalty_freq = 0.1f; p.penalty_present = 0.2f; }
                std::normal_distribution<float> nd(0.0f, 2.5f);
                std::vector<std::vector<float>> logits((size_t) T, std::vector<float>((size_t) nv));
                std::vector<float> flat((size_t) T * nv);
                for (int t = 0; t < T; ++t) {
                    for (int v = 0; v < nv; ++v) logits[(size_t) t][(size_t) v] = nd(g);
                    // a few clustered peaks, so top_p / min_p cut at interesting places
                    for (int j = 0; j < 6; ++j) logits[(size_t) t][g() % nv] += 4.0f + (float) (g() % 100) / 25.0f;
                    std::copy(logits[(size_t) t].begin(), logits[(size_t) t].end(), flat.begin() + (size_t) t * nv);
                }
                std::vector<int32_t> hist((size_t) T * 64, -1);
                std::vector<std::vector<int>> rowhist((size_t) T);
                if (pen)
                    for (int t = 0; t < T; ++t) {
                        for (int i = 0; i < 40; ++i) hist[(size_t) t * 64 + 24 + (size_t) i] = -1;
                        rowhist[(size_t) t].clear();
                        for (int i = 0; i < 32; ++i) {
                            const int v = (int) (g() % 200);
                            hist[(size_t) t * 64 + 32 + (size_t) i] = v;   // the last 32 slots
                            rowhist[(size_t) t].push_back(v);
                        }
                    }
                // host: p lists, q lists, drafts
                std::vector<PList> P((size_t) T), Q((size_t) T);
                const int n_q = (int) (g() % (T));   // 0 .. T-1 rows with a list
                std::vector<int32_t> dtok((size_t) (T - 1), 0);
                std::vector<int32_t> qbuf((size_t) T * strata::core::kSpecQStride, -1);
                for (int t = 0; t < T; ++t) P[(size_t) t] = chain_list(logits[(size_t) t], rowhist[(size_t) t], p);
                for (int t = 0; t < T - 1; ++t) {
                    if (t < n_q) {
                        // the drafter's own chain: a perturbed copy, its own top_k / top_p / temperature, no penalties
                        std::vector<float> lq = logits[(size_t) t];
                        for (float& x : lq) x += 0.7f * nd(g) / 2.5f;
                        SamplerParams q;
                        q.top_k = tk[g() % 5]; q.top_p = tp[g() % 3]; q.min_p = 0.0f; q.temperature = tt[g() % 4];
                        Q[(size_t) t] = chain_list(lq, {}, q);
                        int32_t* row = qbuf.data() + (size_t) t * strata::core::kSpecQStride;
                        float* prow = (float*) (row + strata::core::kSpecQEntries);
                        for (size_t i = 0; i < Q[(size_t) t].id.size(); ++i) { row[i] = Q[(size_t) t].id[i]; prow[i] = Q[(size_t) t].pf[i]; }
                        // the draft: drawn from q
                        const float u = (float) (g() >> 40) * (1.0f / 16777216.0f);
                        double cum = 0.0;
                        int32_t d = Q[(size_t) t].id.back();
                        for (size_t i = 0; i < Q[(size_t) t].id.size(); ++i) { cum += Q[(size_t) t].p[i]; if ((double) u < cum) { d = Q[(size_t) t].id[i]; break; } }
                        dtok[(size_t) t] = d;
                    } else {
                        const int r = (int) (g() % 10);
                        const PList& L = P[(size_t) t];
                        dtok[(size_t) t] = r < 6 ? L.id[g() % std::min<size_t>(L.id.size(), 5)] : (int32_t) (g() % nv);
                    }
                }
                check(cudaMemcpy(d_logits, flat.data(), flat.size() * sizeof(float), cudaMemcpyHostToDevice), "up logits");
                check(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up hist");
                check(cudaMemcpy(d_dtok, dtok.data(), dtok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up dtok");
                check(cudaMemcpy(d_q, qbuf.data(), qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up q");
                const bool ran = strata::kernels::sample_tokens_spec(d_logits, T, nv, pen ? d_hist : nullptr, pen ? 64 : 0, p,
                                                                     d_dtok, d_q, n_q, d_out, nullptr);
                if (!ran) { std::printf("sample_tokens_spec did not run (nv %d T %d)\n", nv, T); return 1; }
                check(cudaDeviceSynchronize(), "sync");
                int out[kMaxT];
                check(cudaMemcpy(out, d_out, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "down");
                for (int t = 0; t < T; ++t) {
                    const uint64_t pos = p.counter + (uint64_t) t;
                    const SpecP sp{P[(size_t) t].id.data(), P[(size_t) t].p.data(), (int) P[(size_t) t].id.size()};
                    int32_t want;
                    if (t == T - 1) {
                        want = strata::core::spec_sample(sp, host_philox_uniform(p.seed, pos));
                        ++plain;
                    } else {
                        SpecQ sq{nullptr, nullptr, -1};
                        if (t < n_q) sq = SpecQ{Q[(size_t) t].id.data(), Q[(size_t) t].pf.data(), (int) Q[(size_t) t].id.size()};
                        const auto r = strata::core::spec_verify_row(sp, dtok[(size_t) t], sq,
                                                                     host_philox_uniform(p.seed, pos | strata::core::kSpecCtrAccept),
                                                                     host_philox_uniform(p.seed, pos | strata::core::kSpecCtrResid));
                        want = r.token;
                        (r.accepted ? accepted : rejected) += 1;
                        qrows_total += t < n_q;
                    }
                    ++rows;
                    if (out[t] != want) {
                        if (++bad <= 10)
                            std::printf("MISMATCH nv %d T %d row %d: kernel %d host %d (draft %d, n_q %d, top_k %d top_p %.2f min_p %.2f temp %.1f%s)\n",
                                        nv, T, t, out[t], want, t < T - 1 ? dtok[(size_t) t] : -1, n_q, p.top_k, p.top_p, p.min_p,
                                        p.temperature, pen ? " penalties" : "");
                    }
                }
            }
        }
    }
    std::printf("spec_verify_parity: %lld rows (%lld drafts kept, %lld rejected, %lld plain last rows, %lld with a q list): %lld mismatches\n",
                rows, accepted, rejected, plain, qrows_total, bad);
    cudaFree(d_logits); cudaFree(d_out); cudaFree(d_hist); cudaFree(d_dtok); cudaFree(d_q);
    if (bad != 0) return 1;

    // ---- Bit-exact parity of STRATA_MTP_FAST_PROB_SAMPLE (micro-tuned spec_draft_sample_select vs spec_draft_sample)
    // Covers all 3 span templates (<=65536 -> 1024, <=131072 -> 2048, <=262144 -> 4096), top_k in {0,1,5,20,64,100},
    // ties, -inf/-FLT_MAX/+inf/NaN, 2-tier dinv_ out-of-prefix indices, and R_dst == nullptr skip-copy.
    {
        constexpr int kCap = 64;
        constexpr int kStepJ = 2;
        constexpr int64_t kRStride = 8192;
        constexpr int kFullV = 248320;
        constexpr int kTier1V = 106299;
        constexpr int kTier0V = 40525;
        const int cases_nv[] = {1, 17, 1000, kTier0V, kTier1V, kFullV};
        const int tk[] = {1, 5, 20, 64, 0, 100};
        float *d_lref = nullptr, *d_lfast = nullptr, *d_Rsrc = nullptr, *d_Rdst = nullptr;
        float *d_pref = nullptr, *d_pfast = nullptr;
        int32_t *d_iref = nullptr, *d_ifast = nullptr, *d_tok = nullptr, *d_row = nullptr, *d_step = nullptr;
        int32_t *d_rref = nullptr, *d_rfast = nullptr, *d_qref = nullptr, *d_qfast = nullptr;
        int32_t *d_sub = nullptr, *d_inv = nullptr;
        SamplerParams* d_sp = nullptr;
        void* d_sc = nullptr;
        int32_t *h_mout = nullptr, *m_mout = nullptr;
        float *h_mprob = nullptr, *m_mprob = nullptr;
        check(cudaMalloc((void**) &d_lref, (size_t) kFullV * sizeof(float)), "malloc lref");
        check(cudaMalloc((void**) &d_lfast, (size_t) kFullV * sizeof(float)), "malloc lfast");
        check(cudaMalloc((void**) &d_Rsrc, (size_t) 2 * kRStride * sizeof(float)), "malloc Rsrc");
        check(cudaMalloc((void**) &d_Rdst, (size_t) kRStride * sizeof(float)), "malloc Rdst");
        check(cudaMalloc((void**) &d_pref, sizeof(float)), "malloc pref");
        check(cudaMalloc((void**) &d_pfast, sizeof(float)), "malloc pfast");
        check(cudaMalloc((void**) &d_iref, sizeof(int32_t)), "malloc iref");
        check(cudaMalloc((void**) &d_ifast, sizeof(int32_t)), "malloc ifast");
        check(cudaMalloc((void**) &d_tok, sizeof(int32_t)), "malloc tok");
        check(cudaMalloc((void**) &d_row, sizeof(int32_t)), "malloc row");
        check(cudaMalloc((void**) &d_step, 4 * sizeof(int32_t)), "malloc step");
        check(cudaMalloc((void**) &d_rref, (size_t) (kCap + 8) * sizeof(int32_t)), "malloc rref");
        check(cudaMalloc((void**) &d_rfast, (size_t) (kCap + 8) * sizeof(int32_t)), "malloc rfast");
        check(cudaMalloc((void**) &d_qref, (size_t) 4 * strata::core::kSpecQStride * sizeof(int32_t)), "malloc qref");
        check(cudaMalloc((void**) &d_qfast, (size_t) 4 * strata::core::kSpecQStride * sizeof(int32_t)), "malloc qfast");
        check(cudaMalloc((void**) &d_sub, (size_t) kTier1V * sizeof(int32_t)), "malloc sub");
        check(cudaMalloc((void**) &d_inv, (size_t) kFullV * sizeof(int32_t)), "malloc inv");
        check(cudaMalloc((void**) &d_sp, sizeof(SamplerParams)), "malloc sp");
        check(cudaMalloc(&d_sc, strata::kernels::coupled_draft_scratch_bytes(kFullV)), "malloc sc");
        check(cudaHostAlloc((void**) &h_mout, 64, cudaHostAllocMapped), "host mout");
        check(cudaHostAlloc((void**) &h_mprob, 64, cudaHostAllocMapped), "host mprob");
        check(cudaHostGetDevicePointer((void**) &m_mout, h_mout, 0), "dev mout");
        check(cudaHostGetDevicePointer((void**) &m_mprob, h_mprob, 0), "dev mprob");

        // 2-tier subset table: [0..kTier0V-1] base + [kTier0V..kTier1V-1] tier-1 (tests dinv_ >= nv safety!)
        std::vector<int32_t> h_sub(kTier1V), h_inv(kFullV, -1);
        for (int i = 0; i < kTier1V; ++i) {
            const int32_t id = (i * 2 + 1) % kFullV;
            h_sub[(size_t) i] = id;
            h_inv[(size_t) id] = i;
        }
        check(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up sub");
        check(cudaMemcpy(d_inv, h_inv.data(), h_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up inv");

        std::vector<float> h_Rsrc((size_t) 2 * kRStride);
        for (size_t i = 0; i < h_Rsrc.size(); ++i) h_Rsrc[i] = (float) ((int) (i % 97) - 48) * 0.125f;
        check(cudaMemcpy(d_Rsrc, h_Rsrc.data(), h_Rsrc.size() * sizeof(float), cudaMemcpyHostToDevice), "up Rsrc");
        const int32_t h_row = 1;
        check(cudaMemcpy(d_row, &h_row, sizeof(int32_t), cudaMemcpyHostToDevice), "up row");

        long long fast_cases = 0, fast_bad = 0;
        std::normal_distribution<float> nd(0.0f, 2.5f);
        for (int nv : cases_nv) {
            const bool use_sub = (nv == kTier0V || nv == kTier1V);
            std::vector<float> lhost((size_t) nv);
            for (int rep = 0; rep < 12; ++rep) {
                for (int v = 0; v < nv; ++v) lhost[(size_t) v] = nd(g);
                for (int b = 0; b < 6 && nv > 0; ++b) lhost[g() % (size_t) nv] += 4.5f;
                // Deliberate edge cases on rep 10 (exact ties + -inf + NaN) and rep 11 (R_dst == nullptr skip-copy)
                if (rep == 10 && nv >= 16) {
                    lhost[0] = 9.0f; lhost[3] = 9.0f; lhost[7] = 9.0f; lhost[nv - 1] = 9.0f;
                    lhost[2] = -std::numeric_limits<float>::infinity();
                    lhost[4] = std::numeric_limits<float>::quiet_NaN();
                    lhost[5] = -std::numeric_limits<float>::max();
                }
                const bool skip_r = (rep == 11);
                SamplerParams p;
                p.top_k = tk[rep % 6];
                p.top_p = (rep % 2 == 0) ? 0.95f : 0.6f;
                p.min_p = (rep % 3 == 0) ? 0.05f : 0.0f;
                p.temperature = (rep % 2 == 0) ? 0.6f : 1.0f;
                p.seed = g();
                const bool pen = (rep % 2 == 1);
                if (pen) { p.penalty_last_n = 24; p.penalty_repeat = 1.15f; p.penalty_freq = 0.08f; p.penalty_present = 0.15f; }
                const int gate_pick = rep % 2;
                const float tscale = (rep % 3 == 1) ? 0.8f : 1.0f;
                std::vector<int32_t> h_ring(kCap + 8, -1);
                for (int i = 0; i < 32; ++i) {
                    // For Tier-0 nv, deliberately inject Tier-1 history tokens (dinv_ >= nv) to test bounds safety!
                    h_ring[(size_t) (kCap - 32 + i)] = use_sub ? h_sub[g() % kTier1V] : (int32_t) (g() % nv);
                }
                h_ring[kCap] = use_sub ? h_sub[17 % kTier1V] : (17 % nv);
                h_ring[kCap + 1] = use_sub ? h_sub[kTier0V + 5] : (29 % nv);
                const int32_t h_step[4] = {(int32_t) (100 + rep), 101 + rep, 25, 101 + rep};
                check(cudaMemcpy(d_sp, &p, sizeof(SamplerParams), cudaMemcpyHostToDevice), "up sp");
                check(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice), "up step");
                check(cudaMemcpy(d_lref, lhost.data(), lhost.size() * sizeof(float), cudaMemcpyHostToDevice), "up lref");
                check(cudaMemcpy(d_lfast, lhost.data(), lhost.size() * sizeof(float), cudaMemcpyHostToDevice), "up lfast");
                check(cudaMemcpy(d_rref, h_ring.data(), h_ring.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up rref");
                check(cudaMemcpy(d_rfast, h_ring.data(), h_ring.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up rfast");
                check(cudaMemset(d_qref, 0, (size_t) 4 * strata::core::kSpecQStride * sizeof(int32_t)), "clr qref");
                check(cudaMemset(d_qfast, 0, (size_t) 4 * strata::core::kSpecQStride * sizeof(int32_t)), "clr qfast");
                check(cudaMemset(d_Rdst, 0, (size_t) kRStride * sizeof(float)), "clr Rdst");
                h_mout[kStepJ] = -1;
                h_mprob[kStepJ] = -1.0f;

                strata::kernels::spec_draft_sample(d_lref, nv, use_sub ? d_sub : nullptr, use_sub ? d_inv : nullptr,
                                                   use_sub ? kFullV : nv, d_sp, d_rref, kCap, kStepJ, d_step, d_sc,
                                                   d_iref, d_pref, d_qref, gate_pick, tscale, nullptr);
                const bool ok_fast = strata::kernels::spec_draft_sample_select(
                    d_lfast, nv, use_sub ? d_sub : nullptr, use_sub ? d_inv : nullptr, use_sub ? kFullV : nv,
                    d_sp, d_rfast, kCap, kStepJ, d_step, d_sc, d_Rsrc, kRStride, d_row, skip_r ? nullptr : d_Rdst, d_tok,
                    d_ifast, d_pfast, d_qfast, m_mout, m_mprob, gate_pick, tscale, nullptr);
                check(cudaDeviceSynchronize(), "sync fast prob");
                if (!ok_fast) continue;

                int32_t iref = 0, ifast = 0, tok_out = 0, rref_j = 0, rfast_j = 0;
                float pref = 0.0f, pfast = 0.0f;
                std::vector<int32_t> qref(strata::core::kSpecQStride), qfast(strata::core::kSpecQStride);
                std::vector<float> Rdst((size_t) kRStride);
                check(cudaMemcpy(&iref, d_iref, sizeof(int32_t), cudaMemcpyDeviceToHost), "down iref");
                check(cudaMemcpy(&ifast, d_ifast, sizeof(int32_t), cudaMemcpyDeviceToHost), "down ifast");
                check(cudaMemcpy(&tok_out, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost), "down tok");
                check(cudaMemcpy(&pref, d_pref, sizeof(float), cudaMemcpyDeviceToHost), "down pref");
                check(cudaMemcpy(&pfast, d_pfast, sizeof(float), cudaMemcpyDeviceToHost), "down pfast");
                check(cudaMemcpy(&rref_j, d_rref + kCap + kStepJ, sizeof(int32_t), cudaMemcpyDeviceToHost), "down rref");
                check(cudaMemcpy(&rfast_j, d_rfast + kCap + kStepJ, sizeof(int32_t), cudaMemcpyDeviceToHost), "down rfast");
                check(cudaMemcpy(qref.data(), d_qref + (size_t) kStepJ * strata::core::kSpecQStride,
                                 qref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "down qref");
                check(cudaMemcpy(qfast.data(), d_qfast + (size_t) kStepJ * strata::core::kSpecQStride,
                                 qfast.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "down qfast");
                check(cudaMemcpy(Rdst.data(), d_Rdst, Rdst.size() * sizeof(float), cudaMemcpyDeviceToHost), "down Rdst");
                bool r_ok = true;
                if (skip_r) {
                    for (float x : Rdst) if (x != 0.0f) { r_ok = false; break; }
                } else {
                    r_ok = std::memcmp(Rdst.data(), h_Rsrc.data() + kRStride, (size_t) kRStride * sizeof(float)) == 0;
                }
                const bool q_ok = std::memcmp(qref.data(), qfast.data(), qref.size() * sizeof(int32_t)) == 0;
                const bool p_ok = std::memcmp(&pref, &pfast, sizeof(float)) == 0 &&
                                  std::memcmp(&pref, &h_mprob[kStepJ], sizeof(float)) == 0;
                const bool i_ok = (iref == ifast && iref == tok_out && iref == h_mout[kStepJ] && iref == rref_j && iref == rfast_j);
                ++fast_cases;
                if (!r_ok || !q_ok || !p_ok || !i_ok) {
                    ++fast_bad;
                    std::printf("FAST_PROB MISMATCH nv=%d rep=%d top_k=%d i_ok=%d p_ok=%d q_ok=%d r_ok=%d\n",
                                nv, rep, p.top_k, i_ok ? 1 : 0, p_ok ? 1 : 0, q_ok ? 1 : 0, r_ok ? 1 : 0);
                }
            }
        }
        std::printf("spec_draft_sample_select parity: %lld cases, %lld mismatches\n", fast_cases, fast_bad);
        cudaFree(d_lref); cudaFree(d_lfast); cudaFree(d_Rsrc); cudaFree(d_Rdst);
        cudaFree(d_pref); cudaFree(d_pfast); cudaFree(d_iref); cudaFree(d_ifast);
        cudaFree(d_tok); cudaFree(d_row); cudaFree(d_step); cudaFree(d_rref); cudaFree(d_rfast);
        cudaFree(d_qref); cudaFree(d_qfast); cudaFree(d_sub); cudaFree(d_inv);
        cudaFree(d_sp); cudaFree(d_sc); cudaFreeHost(h_mout); cudaFreeHost(h_mprob);
        if (fast_bad != 0) return 1;
    }

#if !defined(STRATA_USE_HIP)
    // ---- Greedy fused select+prob+cond parity (mtp_greedy_select_prob_cond vs CPU exact reference)
    {
        constexpr int64_t kRStride = 8192;
        constexpr int kFullV = 248320;
        const int g_nvs[] = {1, 17, 40525, 106299, kFullV};
        float *d_lg = nullptr, *d_Rsrc = nullptr, *d_Rdst = nullptr, *d_prob = nullptr;
        int32_t *d_id = nullptr, *d_tok = nullptr, *d_row = nullptr, *d_sub = nullptr;
        void* d_sc = nullptr;
        int32_t *h_mout = nullptr, *m_mout = nullptr;
        float *h_mprob = nullptr, *m_mprob = nullptr;
        check(cudaMalloc((void**) &d_lg, (size_t) kFullV * sizeof(float)), "malloc glg");
        check(cudaMalloc((void**) &d_Rsrc, (size_t) 2 * kRStride * sizeof(float)), "malloc gRsrc");
        check(cudaMalloc((void**) &d_Rdst, (size_t) kRStride * sizeof(float)), "malloc gRdst");
        check(cudaMalloc((void**) &d_prob, sizeof(float)), "malloc gprob");
        check(cudaMalloc((void**) &d_id, sizeof(int32_t)), "malloc gid");
        check(cudaMalloc((void**) &d_tok, sizeof(int32_t)), "malloc gtok");
        check(cudaMalloc((void**) &d_row, sizeof(int32_t)), "malloc grow");
        check(cudaMalloc((void**) &d_sub, (size_t) 106299 * sizeof(int32_t)), "malloc gsub");
        check(cudaMalloc(&d_sc, 2048), "malloc gsc");
        check(cudaMemset(d_sc, 0, 2048), "clr gsc");
        check(cudaHostAlloc((void**) &h_mout, 64, cudaHostAllocMapped), "host gmout");
        check(cudaHostAlloc((void**) &h_mprob, 64, cudaHostAllocMapped), "host gmprob");
        check(cudaHostGetDevicePointer((void**) &m_mout, h_mout, 0), "dev gmout");
        check(cudaHostGetDevicePointer((void**) &m_mprob, h_mprob, 0), "dev gmprob");

        std::vector<int32_t> h_sub(106299);
        for (int i = 0; i < 106299; ++i) h_sub[(size_t) i] = (i * 2 + 5) % kFullV;
        check(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up gsub");
        std::vector<float> h_Rsrc((size_t) 2 * kRStride);
        for (size_t i = 0; i < h_Rsrc.size(); ++i) h_Rsrc[i] = (float) ((int) (i % 71) - 35) * 0.25f;
        check(cudaMemcpy(d_Rsrc, h_Rsrc.data(), h_Rsrc.size() * sizeof(float), cudaMemcpyHostToDevice), "up gRsrc");
        const int32_t h_row = 1;
        check(cudaMemcpy(d_row, &h_row, sizeof(int32_t), cudaMemcpyHostToDevice), "up grow");

        long long g_cases = 0, g_bad = 0;
        std::normal_distribution<float> nd(0.0f, 2.0f);
        for (int nv : g_nvs) {
            const bool use_sub = (nv == 40525 || nv == 106299);
            std::vector<float> lg((size_t) nv);
            for (int rep = 0; rep < 3; ++rep) {
                for (int v = 0; v < nv; ++v) lg[(size_t) v] = nd(g);
                if (rep == 1 && nv >= 8) {
                    lg[2] = 12.5f; lg[5] = 12.5f; lg[nv - 1] = 12.5f;   // tie -> smallest index 2 must win
                    lg[1] = -std::numeric_limits<float>::infinity();
                } else if (nv > 0) {
                    lg[g() % (size_t) nv] += 8.0f;
                }
                const bool skip_r = (rep == 2);
                double max_v = -std::numeric_limits<double>::infinity();
                int best_i = 0;
                for (int v = 0; v < nv; ++v) {
                    if ((double) lg[(size_t) v] > max_v) { max_v = (double) lg[(size_t) v]; best_i = v; }
                }
                double sum_e = 0.0;
                for (int v = 0; v < nv; ++v) sum_e += std::exp((double) lg[(size_t) v] - max_v);
                const float ref_prob = (float) (1.0 / sum_e);
                const int32_t ref_tok = use_sub ? h_sub[(size_t) best_i] : best_i;

                check(cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice), "up glg");
                check(cudaMemset(d_Rdst, 0, (size_t) kRStride * sizeof(float)), "clr gRdst");
                h_mout[1] = -1; h_mprob[1] = -1.0f;
                const bool ok = strata::kernels::mtp_greedy_select_prob_cond(
                    d_lg, nv, use_sub ? d_sub : nullptr, d_Rsrc, kRStride, d_row, skip_r ? nullptr : d_Rdst,
                    d_id, d_prob, d_tok, m_mout, 1, m_mprob, d_sc, nullptr, nullptr);
                check(cudaDeviceSynchronize(), "sync gcond");
                if (!ok) continue;

                int32_t gid = -1, gtok = -1;
                float gprob = -1.0f;
                std::vector<float> Rdst((size_t) kRStride);
                check(cudaMemcpy(&gid, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost), "down gid");
                check(cudaMemcpy(&gtok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost), "down gtok");
                check(cudaMemcpy(&gprob, d_prob, sizeof(float), cudaMemcpyDeviceToHost), "down gprob");
                check(cudaMemcpy(Rdst.data(), d_Rdst, Rdst.size() * sizeof(float), cudaMemcpyDeviceToHost), "down gRdst");
                bool r_ok = true;
                if (skip_r) { for (float x : Rdst) if (x != 0.0f) { r_ok = false; break; } }
                else r_ok = std::memcmp(Rdst.data(), h_Rsrc.data() + kRStride, (size_t) kRStride * sizeof(float)) == 0;
                const bool id_ok = (gid == ref_tok && gtok == ref_tok && h_mout[1] == ref_tok);
                const bool pr_ok = (std::fabs(gprob - ref_prob) <= 2e-5f && std::memcmp(&gprob, &h_mprob[1], sizeof(float)) == 0);
                ++g_cases;
                if (!id_ok || !pr_ok || !r_ok) {
                    ++g_bad;
                    std::printf("GREEDY_COND MISMATCH nv=%d rep=%d tok=%d/%d prob=%.6f/%.6f r_ok=%d\n",
                                nv, rep, gid, ref_tok, gprob, ref_prob, r_ok ? 1 : 0);
                }
            }
        }
        std::printf("mtp_greedy_select_prob_cond parity: %lld cases, %lld mismatches\n", g_cases, g_bad);
        cudaFree(d_lg); cudaFree(d_Rsrc); cudaFree(d_Rdst); cudaFree(d_prob);
        cudaFree(d_id); cudaFree(d_tok); cudaFree(d_row); cudaFree(d_sub); cudaFree(d_sc);
        cudaFreeHost(h_mout); cudaFreeHost(h_mprob);
        if (g_bad != 0) return 1;
    }
#endif

#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    // ---- CUDA 12.4+ direct-capture conditional graph + fused step-end + multi-slot isolation + T=0<->T>0 test
    {
        auto make_logits = [](int nv, int best_idx, float target_p) {
            std::vector<float> lg((size_t) nv, 0.0f);
            // Softmax peak: exp(peak) / (exp(peak) + (nv - 1)) = target_p -> peak = log((nv - 1) * p / (1 - p))
            const double p = std::min(0.9999, std::max(0.01, (double) target_p));
            lg[(size_t) best_idx] = (float) std::log((double) (nv - 1) * p / (1.0 - p));
            return lg;
        };
        constexpr int kNV = 1024;
        struct Slot {
            cudaStream_t s = nullptr;
            float *d_lg[3] = {}, *d_cum = nullptr, *d_prob = nullptr;
            int32_t *d_id = nullptr, *d_tok = nullptr;
            void* d_sc = nullptr;
            float *h_gate = nullptr, *m_gate = nullptr, *h_mprob = nullptr, *m_mprob = nullptr;
            int32_t *h_mout = nullptr, *m_mout = nullptr;
            cudaGraphExec_t exec = nullptr;
        };
        Slot sl[2];
        const int32_t want_ids[2][3] = {{11, 22, 33}, {44, 55, 66}};
        const float slot_probs[2][3] = {{0.80f, 0.25f, 0.90f}, {0.92f, 0.90f, 0.90f}};
        for (int b = 0; b < 2; ++b) {
            check(cudaStreamCreateWithFlags(&sl[b].s, cudaStreamNonBlocking), "slot stream");
            check(cudaMalloc((void**) &sl[b].d_cum, 4 * sizeof(float)), "slot cum");
            check(cudaMalloc((void**) &sl[b].d_prob, sizeof(float)), "slot prob");
            check(cudaMalloc((void**) &sl[b].d_id, sizeof(int32_t)), "slot id");
            check(cudaMalloc((void**) &sl[b].d_tok, sizeof(int32_t)), "slot tok");
            check(cudaMalloc(&sl[b].d_sc, 2048), "slot sc");
            check(cudaMemset(sl[b].d_sc, 0, 2048), "clr slot sc");
            check(cudaHostAlloc((void**) &sl[b].h_gate, 64, cudaHostAllocMapped), "slot hgate");
            check(cudaHostAlloc((void**) &sl[b].h_mout, 64, cudaHostAllocMapped), "slot hmout");
            check(cudaHostAlloc((void**) &sl[b].h_mprob, 64, cudaHostAllocMapped), "slot hmprob");
            check(cudaHostGetDevicePointer((void**) &sl[b].m_gate, sl[b].h_gate, 0), "slot mgate");
            check(cudaHostGetDevicePointer((void**) &sl[b].m_mout, sl[b].h_mout, 0), "slot mmout");
            check(cudaHostGetDevicePointer((void**) &sl[b].m_mprob, sl[b].h_mprob, 0), "slot mmprob");
            for (int j = 0; j < 3; ++j) {
                auto lg = make_logits(kNV, want_ids[b][j], slot_probs[b][j]);
                check(cudaMalloc((void**) &sl[b].d_lg[j], (size_t) kNV * sizeof(float)), "slot lg");
                check(cudaMemcpy(sl[b].d_lg[j], lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice), "up slg");
            }
            // Direct cudaStreamBeginCaptureToGraph into root_g and conditional body_g (no child-graph wrappers)
            cudaGraph_t root_g = nullptr;
            check(cudaGraphCreate(&root_g, 0), "slot root");
            cudaGraphConditionalHandle h1{}, h2{};
            check(cudaGraphConditionalHandleCreate(&h1, root_g, 0, cudaGraphCondAssignDefault), "slot h1");
            check(cudaGraphConditionalHandleCreate(&h2, root_g, 0, cudaGraphCondAssignDefault), "slot h2");

            check(cudaStreamBeginCaptureToGraph(sl[b].s, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
                  "slot cap0");
            const strata::kernels::MtpCondTail t0{sl[b].m_gate, sl[b].d_cum, (unsigned long long) h1, 1};
            strata::kernels::mtp_greedy_select_prob_cond(sl[b].d_lg[0], kNV, nullptr, nullptr, 0, nullptr, nullptr,
                                                         sl[b].d_id, sl[b].d_prob, sl[b].d_tok, sl[b].m_mout, 0,
                                                         sl[b].m_mprob, sl[b].d_sc, &t0, sl[b].s);
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            const cudaGraphNode_t* raw_deps = nullptr;
            size_t n_deps = 0;
#if CUDART_VERSION >= 13000
            check(cudaStreamGetCaptureInfo(sl[b].s, &cst, nullptr, nullptr, &raw_deps, nullptr, &n_deps), "capinfo0");
#else
            check(cudaStreamGetCaptureInfo_v3(sl[b].s, &cst, nullptr, nullptr, &raw_deps, nullptr, &n_deps), "capinfo0");
#endif
            std::vector<cudaGraphNode_t> prev(raw_deps, raw_deps + n_deps);
            cudaGraph_t cap0 = nullptr;
            check(cudaStreamEndCapture(sl[b].s, &cap0), "end cap0");

            cudaGraphNodeParams p1{};
            p1.type = cudaGraphNodeTypeConditional;
            p1.conditional.handle = h1;
            p1.conditional.type = cudaGraphCondTypeIf;
            p1.conditional.size = 1;
            cudaGraphNode_t c1 = nullptr;
#if CUDART_VERSION >= 13000
            check(cudaGraphAddNode(&c1, root_g, prev.data(), nullptr, prev.size(), &p1), "add slot c1");
#else
            check(cudaGraphAddNode(&c1, root_g, prev.data(), prev.size(), &p1), "add slot c1");
#endif
            check(cudaStreamBeginCaptureToGraph(sl[b].s, p1.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                cudaStreamCaptureModeThreadLocal), "slot cap1");
            const strata::kernels::MtpCondTail t1{nullptr, sl[b].d_cum, (unsigned long long) h2, 0};
            strata::kernels::mtp_greedy_select_prob_cond(sl[b].d_lg[1], kNV, nullptr, nullptr, 0, nullptr, nullptr,
                                                         sl[b].d_id, sl[b].d_prob, sl[b].d_tok, sl[b].m_mout, 1,
                                                         sl[b].m_mprob, sl[b].d_sc, &t1, sl[b].s);
            cudaGraph_t cap1 = nullptr;
            check(cudaStreamEndCapture(sl[b].s, &cap1), "end cap1");

            cudaGraphNodeParams p2{};
            p2.type = cudaGraphNodeTypeConditional;
            p2.conditional.handle = h2;
            p2.conditional.type = cudaGraphCondTypeIf;
            p2.conditional.size = 1;
            cudaGraphNode_t c2 = nullptr;
#if CUDART_VERSION >= 13000
            check(cudaGraphAddNode(&c2, root_g, &c1, nullptr, 1, &p2), "add slot c2");
#else
            check(cudaGraphAddNode(&c2, root_g, &c1, 1, &p2), "add slot c2");
#endif
            check(cudaStreamBeginCaptureToGraph(sl[b].s, p2.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                cudaStreamCaptureModeThreadLocal), "slot cap2");
            strata::kernels::mtp_greedy_select_prob_cond(sl[b].d_lg[2], kNV, nullptr, nullptr, 0, nullptr, nullptr,
                                                         sl[b].d_id, sl[b].d_prob, sl[b].d_tok, sl[b].m_mout, 2,
                                                         sl[b].m_mprob, sl[b].d_sc, nullptr, sl[b].s);
            cudaGraph_t cap2 = nullptr;
            check(cudaStreamEndCapture(sl[b].s, &cap2), "end cap2");

            check(cudaGraphInstantiate(&sl[b].exec, root_g, 0), "inst slot");
            cudaGraphDestroy(root_g);
        }

        int cond_bad = 0;
        // Concurrent 2-slot isolation: slot 0 stops after step 1 (0.80*0.25=0.20 < 0.25 -> [11, 22, -2]),
        // while slot 1 runs all 3 steps (0.92*0.90=0.828 >= 0.25 -> [44, 55, 66]) simultaneously on separate streams!
        for (int b = 0; b < 2; ++b) {
            sl[b].h_mout[0] = sl[b].h_mout[1] = sl[b].h_mout[2] = -1;
            sl[b].h_gate[0] = 0.0f;
            sl[b].h_gate[1] = 0.25f;
        }
        check(cudaGraphLaunch(sl[0].exec, sl[0].s), "launch s0");
        check(cudaGraphLaunch(sl[1].exec, sl[1].s), "launch s1");
        check(cudaStreamSynchronize(sl[0].s), "sync s0");
        check(cudaStreamSynchronize(sl[1].s), "sync s1");
        if (sl[0].h_mout[0] != 11 || sl[0].h_mout[1] != 22 || sl[0].h_mout[2] != -2) {
            ++cond_bad;
            std::printf("DIRECT_COND slot0 MISMATCH: [%d,%d,%d] want [11,22,-2]\n",
                        sl[0].h_mout[0], sl[0].h_mout[1], sl[0].h_mout[2]);
        }
        if (sl[1].h_mout[0] != 44 || sl[1].h_mout[1] != 55 || sl[1].h_mout[2] != 66) {
            ++cond_bad;
            std::printf("DIRECT_COND slot1 MISMATCH: [%d,%d,%d] want [44,55,66]\n",
                        sl[1].h_mout[0], sl[1].h_mout[1], sl[1].h_mout[2]);
        }
        // Re-run slot 0 with min_p=0.90, tau=0.0 (stops after step 0 -> [11, -2, -1]) and min_p=0, tau=0 ([11, 22, 33])
        sl[0].h_mout[0] = sl[0].h_mout[1] = sl[0].h_mout[2] = -1;
        sl[0].h_gate[0] = 0.90f; sl[0].h_gate[1] = 0.0f;
        check(cudaGraphLaunch(sl[0].exec, sl[0].s), "launch s0 minp");
        check(cudaStreamSynchronize(sl[0].s), "sync s0 minp");
        if (sl[0].h_mout[0] != 11 || sl[0].h_mout[1] != -2 || sl[0].h_mout[2] != -1) {
            ++cond_bad;
            std::printf("DIRECT_COND slot0 minp MISMATCH: [%d,%d,%d] want [11,-2,-1]\n",
                        sl[0].h_mout[0], sl[0].h_mout[1], sl[0].h_mout[2]);
        }
        sl[0].h_mout[0] = sl[0].h_mout[1] = sl[0].h_mout[2] = -1;
        sl[0].h_gate[0] = 0.0f; sl[0].h_gate[1] = 0.0f;
        check(cudaGraphLaunch(sl[0].exec, sl[0].s), "launch s0 full");
        check(cudaStreamSynchronize(sl[0].s), "sync s0 full");
        if (sl[0].h_mout[0] != 11 || sl[0].h_mout[1] != 22 || sl[0].h_mout[2] != 33) {
            ++cond_bad;
            std::printf("DIRECT_COND slot0 full MISMATCH: [%d,%d,%d] want [11,22,33]\n",
                        sl[0].h_mout[0], sl[0].h_mout[1], sl[0].h_mout[2]);
        }
        // Stochastic fused spec_draft_sample_select conditional graph alternating with greedy (T=0 <-> T>0 mode switch)
        {
            constexpr int kSCap = 32;
            SamplerParams hsp{};
            hsp.temperature = 1.0f; hsp.top_k = 20; hsp.top_p = 1.0f; hsp.min_p = 0.0f; hsp.seed = 4242ull;
            SamplerParams* d_sp = nullptr;
            int32_t *d_ring = nullptr, *d_sstep = nullptr, *d_sq = nullptr;
            void* d_ssc = nullptr;
            check(cudaMalloc((void**) &d_sp, sizeof(SamplerParams)), "scond sp");
            check(cudaMalloc((void**) &d_ring, (size_t) (kSCap + 8) * sizeof(int32_t)), "scond ring");
            check(cudaMalloc((void**) &d_sstep, 4 * sizeof(int32_t)), "scond step");
            check(cudaMalloc((void**) &d_sq, (size_t) 4 * strata::core::kSpecQStride * sizeof(int32_t)), "scond q");
            check(cudaMalloc(&d_ssc, strata::kernels::coupled_draft_scratch_bytes(kNV)), "scond sc");
            check(cudaMemcpy(d_sp, &hsp, sizeof(SamplerParams), cudaMemcpyHostToDevice), "up scond sp");
            check(cudaMemset(d_ring, 0, (size_t) (kSCap + 8) * sizeof(int32_t)), "clr scond ring");
            const int32_t srec[4] = {10, 11, 2, 11};
            check(cudaMemcpy(d_sstep, srec, sizeof(srec), cudaMemcpyHostToDevice), "up scond step");

            cudaGraph_t sroot = nullptr;
            check(cudaGraphCreate(&sroot, 0), "scond root");
            cudaGraphConditionalHandle sh1{};
            check(cudaGraphConditionalHandleCreate(&sh1, sroot, 0, cudaGraphCondAssignDefault), "scond h1");
            check(cudaStreamBeginCaptureToGraph(sl[0].s, sroot, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
                  "scond cap0");
            const strata::kernels::MtpCondTail st0{sl[0].m_gate, sl[0].d_cum, (unsigned long long) sh1, 1};
            strata::kernels::spec_draft_sample_select(sl[0].d_lg[0], kNV, nullptr, nullptr, kNV, d_sp, d_ring, kSCap,
                                                      0, d_sstep, d_ssc, nullptr, 0, nullptr, nullptr, sl[0].d_tok,
                                                      sl[0].d_id, sl[0].d_prob, d_sq, sl[0].m_mout, sl[0].m_mprob,
                                                      0, 1.0f, sl[0].s, &st0);
            cudaStreamCaptureStatus scst = cudaStreamCaptureStatusNone;
            const cudaGraphNode_t* sdeps = nullptr;
            size_t nsdeps = 0;
#if CUDART_VERSION >= 13000
            check(cudaStreamGetCaptureInfo(sl[0].s, &scst, nullptr, nullptr, &sdeps, nullptr, &nsdeps), "scond info");
#else
            check(cudaStreamGetCaptureInfo_v3(sl[0].s, &scst, nullptr, nullptr, &sdeps, nullptr, &nsdeps), "scond info");
#endif
            std::vector<cudaGraphNode_t> sprev(sdeps, sdeps + nsdeps);
            cudaGraph_t scap0 = nullptr;
            check(cudaStreamEndCapture(sl[0].s, &scap0), "scond end0");
            cudaGraphNodeParams sp1{};
            sp1.type = cudaGraphNodeTypeConditional;
            sp1.conditional.handle = sh1;
            sp1.conditional.type = cudaGraphCondTypeIf;
            sp1.conditional.size = 1;
            cudaGraphNode_t sc1 = nullptr;
#if CUDART_VERSION >= 13000
            check(cudaGraphAddNode(&sc1, sroot, sprev.data(), nullptr, sprev.size(), &sp1), "scond add c1");
#else
            check(cudaGraphAddNode(&sc1, sroot, sprev.data(), sprev.size(), &sp1), "scond add c1");
#endif
            check(cudaStreamBeginCaptureToGraph(sl[0].s, sp1.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                cudaStreamCaptureModeThreadLocal), "scond cap1");
            strata::kernels::spec_draft_sample_select(sl[0].d_lg[1], kNV, nullptr, nullptr, kNV, d_sp, d_ring, kSCap,
                                                      1, d_sstep, d_ssc, nullptr, 0, nullptr, nullptr, sl[0].d_tok,
                                                      sl[0].d_id, sl[0].d_prob, d_sq, sl[0].m_mout, sl[0].m_mprob,
                                                      0, 1.0f, sl[0].s, nullptr);
            cudaGraph_t scap1 = nullptr;
            check(cudaStreamEndCapture(sl[0].s, &scap1), "scond end1");
            cudaGraphExec_t sexec = nullptr;
            check(cudaGraphInstantiate(&sexec, sroot, 0), "scond inst");
            cudaGraphDestroy(sroot);

            // Stochastic early stop (tau=0.99 > p_top1 ~ 0.99? Use 0.9999 on top_k=20 where p_top1 = 0.80/(0.80+19*0.20/1023) ~ 0.995 -> tau=0.999 stops)
            sl[0].h_mout[0] = sl[0].h_mout[1] = -1;
            sl[0].h_gate[0] = 0.0f; sl[0].h_gate[1] = 0.999f;
            check(cudaGraphLaunch(sexec, sl[0].s), "launch scond stop");
            check(cudaStreamSynchronize(sl[0].s), "sync scond stop");
            if (sl[0].h_mout[0] < 0 || sl[0].h_mout[1] != -2) {
                ++cond_bad;
                std::printf("DIRECT_COND stoch stop MISMATCH: [%d,%d] prob=%.6f\n",
                            sl[0].h_mout[0], sl[0].h_mout[1], sl[0].h_mprob[0]);
            }
            // Stochastic continue (tau=0.50) -> both steps run, then switch right back to greedy exec!
            sl[0].h_mout[0] = sl[0].h_mout[1] = -1;
            sl[0].h_gate[0] = 0.0f; sl[0].h_gate[1] = 0.50f;
            check(cudaGraphLaunch(sexec, sl[0].s), "launch scond cont");
            check(cudaStreamSynchronize(sl[0].s), "sync scond cont");
            if (sl[0].h_mout[0] < 0 || sl[0].h_mout[1] < 0) {
                ++cond_bad;
                std::printf("DIRECT_COND stoch cont MISMATCH: [%d,%d]\n", sl[0].h_mout[0], sl[0].h_mout[1]);
            }
            sl[0].h_mout[0] = sl[0].h_mout[1] = sl[0].h_mout[2] = -1;
            sl[0].h_gate[0] = 0.0f; sl[0].h_gate[1] = 0.25f;
            check(cudaGraphLaunch(sl[0].exec, sl[0].s), "launch greedy after stoch");
            check(cudaStreamSynchronize(sl[0].s), "sync greedy after stoch");
            if (sl[0].h_mout[0] != 11 || sl[0].h_mout[1] != 22 || sl[0].h_mout[2] != -2) {
                ++cond_bad;
                std::printf("DIRECT_COND greedy-after-stoch MISMATCH: [%d,%d,%d] want [11,22,-2]\n",
                            sl[0].h_mout[0], sl[0].h_mout[1], sl[0].h_mout[2]);
            }
            cudaGraphExecDestroy(sexec);
            cudaFree(d_sp); cudaFree(d_ring); cudaFree(d_sstep); cudaFree(d_sq); cudaFree(d_ssc);
        }
        std::printf("mtp_direct_cond_graph (fused greedy+stoch + 2-slot isolation): 7 cases, %d mismatches\n", cond_bad);
        for (int b = 0; b < 2; ++b) {
            cudaGraphExecDestroy(sl[b].exec);
            for (int j = 0; j < 3; ++j) cudaFree(sl[b].d_lg[j]);
            cudaFree(sl[b].d_cum); cudaFree(sl[b].d_prob); cudaFree(sl[b].d_id); cudaFree(sl[b].d_tok);
            cudaFree(sl[b].d_sc);
            cudaFreeHost(sl[b].h_gate); cudaFreeHost(sl[b].h_mout); cudaFreeHost(sl[b].h_mprob);
            cudaStreamDestroy(sl[b].s);
        }
        if (cond_bad != 0) return 1;
    }

    // ---- Legacy standalone mtp_cond_add_gate_node parity (fallback path)
    {
        float *d_probs = nullptr, *d_cum = nullptr, *h_gate = nullptr, *m_gate = nullptr;
        int32_t *h_mout = nullptr, *m_mout = nullptr;
        int32_t *d_val = nullptr;
        check(cudaMalloc((void**) &d_probs, 4 * sizeof(float)), "malloc cprobs");
        check(cudaMalloc((void**) &d_cum, 4 * sizeof(float)), "malloc ccum");
        check(cudaMalloc((void**) &d_val, 4 * sizeof(int32_t)), "malloc cval");
        check(cudaHostAlloc((void**) &h_gate, 64, cudaHostAllocMapped), "host gate");
        check(cudaHostAlloc((void**) &h_mout, 64, cudaHostAllocMapped), "host cmout");
        check(cudaHostGetDevicePointer((void**) &m_gate, h_gate, 0), "dev gate");
        check(cudaHostGetDevicePointer((void**) &m_mout, h_mout, 0), "dev cmout");
        const float h_probs[4] = {0.80f, 0.25f, 0.90f, 0.90f};
        const int32_t h_vals[4] = {10, 20, 30, 40};
        check(cudaMemcpy(d_probs, h_probs, sizeof(h_probs), cudaMemcpyHostToDevice), "up cprobs");
        check(cudaMemcpy(d_val, h_vals, sizeof(h_vals), cudaMemcpyHostToDevice), "up cvals");

        cudaGraph_t root_g = nullptr;
        check(cudaGraphCreate(&root_g, 0), "create cond root");
        cudaGraphConditionalHandle h1{}, h2{};
        check(cudaGraphConditionalHandleCreate(&h1, root_g, 0, cudaGraphCondAssignDefault), "cond h1");
        check(cudaGraphConditionalHandleCreate(&h2, root_g, 0, cudaGraphCondAssignDefault), "cond h2");

        // Step 0 writes m_mout[0] = 10, gate 0 checks probs[0] = 0.80 -> sets h1
        cudaGraphNode_t n0 = nullptr;
        cudaMemcpy3DParms cp0{};
        cp0.srcPtr = make_cudaPitchedPtr((void*) (d_val + 0), sizeof(int32_t), 1, 1);
        cp0.dstPtr = make_cudaPitchedPtr((void*) (m_mout + 0), sizeof(int32_t), 1, 1);
        cp0.extent = make_cudaExtent(sizeof(int32_t), 1, 1);
        cp0.kind = cudaMemcpyDeviceToDevice;
        check(cudaGraphAddMemcpyNode(&n0, root_g, nullptr, 0, &cp0), "add cp0");
        void* g0_v = nullptr;
        check((cudaError_t) strata::kernels::mtp_cond_add_gate_node(
                  root_g, n0, &g0_v, d_probs + 0, d_cum, m_gate, m_mout, 1, 1, (unsigned long long) h1),
              "add g0");
        cudaGraphNode_t prev = static_cast<cudaGraphNode_t>(g0_v);

        // IF(h1): copy 20 -> m_mout[1], gate 1 checks probs[1] = 0.25 -> sets h2
        cudaGraphNodeParams p1{};
        p1.type = cudaGraphNodeTypeConditional;
        p1.conditional.handle = h1;
        p1.conditional.type = cudaGraphCondTypeIf;
        p1.conditional.size = 1;
        cudaGraphNode_t c1 = nullptr;
#if CUDART_VERSION >= 13000
        check(cudaGraphAddNode(&c1, root_g, &prev, nullptr, 1, &p1), "add c1");
#else
        check(cudaGraphAddNode(&c1, root_g, &prev, 1, &p1), "add c1");
#endif
        cudaGraphNode_t n1 = nullptr;
        cudaMemcpy3DParms cp1 = cp0;
        cp1.srcPtr = make_cudaPitchedPtr((void*) (d_val + 1), sizeof(int32_t), 1, 1);
        cp1.dstPtr = make_cudaPitchedPtr((void*) (m_mout + 1), sizeof(int32_t), 1, 1);
        check(cudaGraphAddMemcpyNode(&n1, p1.conditional.phGraph_out[0], nullptr, 0, &cp1), "add cp1");
        void* g1_v = nullptr;
        check((cudaError_t) strata::kernels::mtp_cond_add_gate_node(
                  p1.conditional.phGraph_out[0], n1, &g1_v, d_probs + 1, d_cum, m_gate, m_mout, 2, 0,
                  (unsigned long long) h2),
              "add g1");

        // IF(h2): copy 30 -> m_mout[2]
        cudaGraphNodeParams p2{};
        p2.type = cudaGraphNodeTypeConditional;
        p2.conditional.handle = h2;
        p2.conditional.type = cudaGraphCondTypeIf;
        p2.conditional.size = 1;
        cudaGraphNode_t c2 = nullptr;
#if CUDART_VERSION >= 13000
        check(cudaGraphAddNode(&c2, root_g, &c1, nullptr, 1, &p2), "add c2");
#else
        check(cudaGraphAddNode(&c2, root_g, &c1, 1, &p2), "add c2");
#endif
        cudaGraphNode_t n2 = nullptr;
        cudaMemcpy3DParms cp2 = cp0;
        cp2.srcPtr = make_cudaPitchedPtr((void*) (d_val + 2), sizeof(int32_t), 1, 1);
        cp2.dstPtr = make_cudaPitchedPtr((void*) (m_mout + 2), sizeof(int32_t), 1, 1);
        check(cudaGraphAddMemcpyNode(&n2, p2.conditional.phGraph_out[0], nullptr, 0, &cp2), "add cp2");

        cudaGraphExec_t exec = nullptr;
        check(cudaGraphInstantiate(&exec, root_g, 0), "instantiate cond");
        cudaGraphDestroy(root_g);

        int cond_bad = 0;
        auto run_case = [&](float min_p, float tau, int32_t e0, int32_t e1, int32_t e2, const char* label) {
            h_mout[0] = h_mout[1] = h_mout[2] = -1;
            h_gate[0] = min_p; h_gate[1] = tau;
            check(cudaGraphLaunch(exec, nullptr), "launch cond");
            check(cudaDeviceSynchronize(), "sync cond");
            if (h_mout[0] != e0 || h_mout[1] != e1 || h_mout[2] != e2) {
                ++cond_bad;
                std::printf("COND_GATE MISMATCH (%s): got [%d, %d, %d] want [%d, %d, %d]\n",
                            label, h_mout[0], h_mout[1], h_mout[2], e0, e1, e2);
            }
        };
        // probs = [0.80, 0.25, 0.90]
        run_case(0.0f, 0.25f, 10, 20, -2, "cum_tau=0.25 stops after step 1 (0.80*0.25=0.20)");
        run_case(0.0f, 0.15f, 10, 20, 30, "cum_tau=0.15 runs all 3 steps (0.20>=0.15)");
        run_case(0.90f, 0.0f, 10, -2, -1, "min_p=0.90 stops after step 0 (0.80<0.90)");
        run_case(0.0f, 0.0f, 10, 20, 30, "min_p=0 tau=0 runs all 3 steps");
        std::printf("mtp_cond_add_gate_node parity: 4 cases, %d mismatches\n", cond_bad);
        cudaGraphExecDestroy(exec);
        cudaFree(d_probs); cudaFree(d_cum); cudaFree(d_val);
        cudaFreeHost(h_gate); cudaFreeHost(h_mout);
        if (cond_bad != 0) return 1;
    }
#endif
    return 0;
}
