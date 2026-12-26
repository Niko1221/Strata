// engine/src/nemochonk/ncx/ncx_spec_sample.hpp - Target distribution builder & lossless Leviathan-Chen rejection sampling (NCX_SPEC_SAMPLED=2).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace ncx {

struct TargetDist {
    static constexpr int MAX_N = 512;
    int32_t ids[MAX_N];
    double probs[MAX_N];
    int n = 0;
    double tot = 0.0;  // sum of probs[0..n-1] (0.0 => degenerate argmax fallback)
};

// Filtered draft proposal q(x) over top-64 exact lm_head logits; n == 0 means 1-hot q(draft_tok) = 1.0.
struct DraftDist {
    static constexpr int MAX_N = 64;
    int32_t ids[MAX_N];
    double probs[MAX_N];
    int n = 0;
    double prob_of(int32_t tok, int32_t draft_tok) const {
        if (n <= 0) return (tok == draft_tok) ? 1.0 : 0.0;
        for (int i = 0; i < n; ++i) if (ids[i] == tok) return probs[i];
        return 0.0;
    }
};

struct SpecDraftCfg {
    static constexpr float DEFAULT_TEMP_SCALE = 0.50f;  // sharpen 1-layer DMTP-5 proposal vs 40-layer target
    bool sample_q = false;
    float temp = 0.f, top_p = 1.f, min_p = 0.f, draft_temp_scale = DEFAULT_TEMP_SCALE;
    int top_k = 0;
    std::mt19937_64* draft_rng = nullptr;
};

// Shared softmax + min_p + top_p filter over pre-sorted (out.ids[0..n-1], logits[0..n-1]); matches stock ncx_sample*.
inline void finalize_target_dist(TargetDist& out, const float* logits, int n, float temp, float top_p, float min_p, bool clamp_keep1) {
    if (n <= 0) { out.n = 0; out.tot = 0.0; return; }
    auto fb = [&]() { out.probs[0] = 1.0; out.n = 1; out.tot = 0.0; };
    if (!(temp > 0.f)) { fb(); return; }
    const double mx = logits[0]; double sum = 0.0, tot = 0.0;
    for (int i = 0; i < n; ++i) { out.probs[i] = std::exp((logits[i] - mx) / temp); sum += out.probs[i]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) { fb(); return; }
    for (int i = 0; i < n; ++i) out.probs[i] /= sum;
    int keep = n;
    if (min_p > 0.f) for (int i = 0; i < n; ++i) if (out.probs[i] < (double)min_p * out.probs[0]) { keep = i; break; }
    if (clamp_keep1 && keep < 1) keep = 1;
    if (top_p < 1.0f) { double c = 0.0; for (int i = 0; i < keep; ++i) { c += out.probs[i]; if (c >= (double)top_p) { keep = i + 1; break; } } }
    for (int i = 0; i < keep; ++i) tot += out.probs[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) { fb(); return; }
    out.n = keep; out.tot = tot;
}

template <class CandT>
inline void build_target_dist_cands(CandT* cands, int cnt, float temp, float top_p, float min_p, int top_k, TargetDist& out) {
    out.n = 0; out.tot = 0.0; if (cnt <= 0) return;
    const int n_sort = std::min(cnt, (top_k > 0 ? std::min(TargetDist::MAX_N, top_k) : TargetDist::MAX_N));
    auto cmp = [](const CandT& a, const CandT& b) { return a.val > b.val || (a.val == b.val && a.id < b.id); };
    if (cnt > n_sort) std::partial_sort(cands, cands + n_sort, cands + cnt, cmp); else std::sort(cands, cands + cnt, cmp);
    float lg[TargetDist::MAX_N]; for (int i = 0; i < n_sort; ++i) { out.ids[i] = cands[i].id; lg[i] = cands[i].val; }
    finalize_target_dist(out, lg, n_sort, temp, top_p, min_p, true);
}

inline void build_target_dist_full(const float* row, size_t vocab, float temp, float top_p, float min_p, int top_k, TargetDist& out) {
    out.n = 0; out.tot = 0.0; const int NC = std::min<int>(TargetDist::MAX_N, (int)vocab); if (NC <= 0) return;
    auto safe_lg = [&](int id) -> float { const float v = row[(size_t)id]; return std::isfinite(v) ? v : -1e30f; };
    std::vector<int> idx(vocab); for (size_t i = 0; i < vocab; ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return safe_lg(a) > safe_lg(b); });
    const int n = (top_k > 0) ? std::min(NC, top_k) : NC;
    float lg[TargetDist::MAX_N]; for (int i = 0; i < n; ++i) { out.ids[i] = idx[(size_t)i]; lg[i] = safe_lg(idx[(size_t)i]); }
    finalize_target_dist(out, lg, n, temp, top_p, min_p, false);
}

inline int sample_target_dist(const TargetDist& d, std::mt19937_64& rng) {
    if (d.n <= 0) return 0;
    if (!(d.tot > 0.0) || !std::isfinite(d.tot)) return d.ids[0];
    const double r = std::uniform_real_distribution<double>(0.0, d.tot)(rng); double c = 0.0;
    for (int i = 0; i < d.n; ++i) { c += d.probs[i]; if (r <= c) return d.ids[i]; }
    return d.ids[0];
}

inline void normalize_target_dist(TargetDist& d) {
    if (d.n <= 0) return;
    if (!(d.tot > 0.0) || !std::isfinite(d.tot)) { d.probs[0] = 1.0; d.n = 1; d.tot = 1.0; return; }
    double s = 0.0; for (int i = 0; i < d.n; ++i) { d.probs[i] /= d.tot; s += d.probs[i]; }
    if (s > 0.0 && std::isfinite(s)) { for (int i = 0; i < d.n; ++i) d.probs[i] /= s; d.tot = 1.0; }
    else { d.probs[0] = 1.0; d.n = 1; d.tot = 1.0; }
}

// Build sharpened draft proposal q_beta(x) ~ exp(z / (temp * temp_scale)) from top-64 logits and draw d ~ q_beta.
inline int sample_draft_from_cands(const int32_t* tok, const float* logit, int cnt, int fallback_tok,
                                   float temp, float top_p, float min_p, int top_k, DraftDist& q_out,
                                   std::mt19937_64& draft_rng, float temp_scale = SpecDraftCfg::DEFAULT_TEMP_SCALE) {
    struct LocalCand { int32_t id; float val; } cands[DraftDist::MAX_N]; int valid = 0;
    for (int i = 0, lim = std::min(cnt, DraftDist::MAX_N); i < lim; ++i) {
        const int32_t id = tok[i]; const float v = logit[i]; if (id < 0 || !std::isfinite(v)) continue;
        bool dup = false;
        for (int j = 0; j < valid; ++j) if (cands[j].id == id) { if (v > cands[j].val) cands[j].val = v; dup = true; break; }
        if (!dup) cands[valid++] = {id, v};
    }
    const float draft_temp = temp * ((temp_scale > 0.f && std::isfinite(temp_scale)) ? temp_scale : 1.0f);
    if (valid <= 0 || !(draft_temp > 0.f)) { q_out.ids[0] = fallback_tok; q_out.probs[0] = 1.0; q_out.n = 1; return fallback_tok; }
    TargetDist td; build_target_dist_cands(cands, valid, draft_temp, top_p, min_p, top_k, td); normalize_target_dist(td);
    q_out.n = std::min(td.n, DraftDist::MAX_N);
    for (int i = 0; i < q_out.n; ++i) { q_out.ids[i] = td.ids[i]; q_out.probs[i] = td.probs[i]; }
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(draft_rng); double c = 0.0;
    for (int i = 0; i < q_out.n; ++i) { c += q_out.probs[i]; if (u < c) return q_out.ids[i]; }
    return q_out.ids[q_out.n - 1];
}

// Cost-gate deterministic suffix tail [mtp_len..total_len) without touching causal MTP prefix [0..mtp_len).
template <class CostFn>
inline int trim_suffix_tail_causal(int mtp_len, const float* probs, int total_len, int max_k,
                                   double prefix_E, double prefix_run, double dt_ms, CostFn&& cost_fn) {
    int best_k = mtp_len;
    double best_r = prefix_E / (cost_fn(mtp_len + 1) + dt_ms), E = prefix_E, run = prefix_run;
    for (int k = mtp_len + 1; k <= total_len && k <= max_k; ++k) {
        run *= (double)probs[k - 1]; E += run;
        const double r = E / (cost_fn(k + 1) + dt_ms);
        if (r > best_r) { best_r = r; best_k = k; }
    }
    return best_k;
}

// Exact Leviathan-Chen rejection over FULL normalized p_norm: accept w.p. min(1, p(d)/q(d)), else sample norm(max(0, p - q)).
inline bool lc_verify_step(const TargetDist& p_norm, const DraftDist& q, int32_t draft_tok,
                           std::mt19937_64& rng, int32_t& out_tok) {
    if (p_norm.n <= 0) { out_tok = draft_tok; return false; }
    double p_d = 0.0;
    for (int i = 0; i < p_norm.n; ++i) if (p_norm.ids[i] == draft_tok) { p_d = p_norm.probs[i]; break; }
    const double q_d = q.prob_of(draft_tok, draft_tok);
    if (p_d > 0.0 && (q_d <= 0.0 || p_d >= q_d || std::uniform_real_distribution<double>(0.0, 1.0)(rng) * q_d < p_d)) {
        out_tok = draft_tok; return true;
    }
    double res[TargetDist::MAX_N], Z = 0.0;
    for (int i = 0; i < p_norm.n; ++i) { const double df = p_norm.probs[i] - q.prob_of(p_norm.ids[i], draft_tok); res[i] = (df > 0.0) ? df : 0.0; Z += res[i]; }
    if (!(Z > 0.0) || !std::isfinite(Z)) { out_tok = sample_target_dist(p_norm, rng); return false; }
    const double u_res = std::uniform_real_distribution<double>(0.0, Z)(rng);
    double c = 0.0; int last_pos = -1;
    for (int i = 0; i < p_norm.n; ++i) if (res[i] > 0.0) { last_pos = i; c += res[i]; if (u_res < c) { out_tok = p_norm.ids[i]; return false; } }
    out_tok = (last_pos >= 0) ? p_norm.ids[last_pos] : p_norm.ids[0];
    return false;
}

}  // namespace ncx
