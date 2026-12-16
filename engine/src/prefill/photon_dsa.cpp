#include "strata/prefill/photon_dsa.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <unordered_map>

namespace strata::prefill {

// Ported from nefon v0.2.5 engine.cu::photon_dsa_build_segments. Detects chat turn
// boundaries from high-id control tokens (>= 151640), picks the cycle-initiator role, and
// partitions the compressed range into tile segments. Falls back to fixed ~24-tile blocks for
// unstructured single-document prompts.
std::vector<PhotonDsaSegment> photon_dsa_build_segments(
    const int64_t* full_tokens, int comp_start, int N_pre, int max_seg_tiles,
    int64_t* out_delim, int64_t* out_role) {
    std::vector<PhotonDsaSegment> segs;
    const int n_tiles = N_pre / 48;
    if (n_tiles <= 0) return segs;

    // 1. O(N) scan for high-ID special/control delimiter tokens (e.g. <|im_start|>). Require
    // >= 2 distinct following tokens (roles) so closing markers like <|im_end|>\n are NOT chosen.
    std::unordered_map<int64_t, int> spec_cnt;
    std::unordered_map<int64_t, std::unordered_map<int64_t, int>> spec_next;
    spec_cnt.reserve(64);
    for (int i = 0; i + 1 < N_pre; ++i) {
        const int64_t tok = full_tokens[comp_start + i];
        if (tok >= 151640) {
            spec_cnt[tok]++;
            spec_next[tok][full_tokens[comp_start + i + 1]]++;
        }
    }
    int64_t best_delim = -1;
    int best_delim_cnt = 0;
    for (const auto& kv : spec_cnt) {
        if (kv.second >= 6 && kv.second <= N_pre / 32 && spec_next[kv.first].size() >= 2 &&
            kv.second > best_delim_cnt) {
            best_delim = kv.first;
            best_delim_cnt = kv.second;
        }
    }

    std::vector<int> raw_cuts;  // token offsets relative to comp_start
    int64_t init_role = -1;
    if (best_delim >= 0) {
        std::unordered_map<int64_t, int> role_cnt;
        std::unordered_map<int64_t, int> role_first;
        std::vector<std::pair<int, int64_t>> marks;
        marks.reserve(static_cast<size_t>(best_delim_cnt));
        for (int i = 0; i + 1 < N_pre; ++i) {
            if (full_tokens[comp_start + i] == best_delim) {
                // Skip sub-messages whose body starts immediately with a special wrapper tag
                // (e.g. <|im_start|>user\n<tool_response> belongs INSIDE the enclosing user turn).
                const bool is_special_submsg =
                    ((i + 2 < N_pre && full_tokens[comp_start + i + 2] >= 151640) ||
                     (i + 3 < N_pre && full_tokens[comp_start + i + 3] >= 151640));
                if (is_special_submsg) continue;
                const int64_t r = full_tokens[comp_start + i + 1];
                marks.push_back({i, r});
                role_cnt[r]++;
                if (role_first.find(r) == role_first.end()) role_first[r] = i;
            }
        }
        // Cycle-initiator role: minimum frequency >= 4 (e.g. 'user' in user/tool/assistant loops),
        // tie-broken by earliest occurrence.
        int best_rc = INT_MAX;
        int best_first = INT_MAX;
        for (const auto& kv : role_cnt) {
            if (kv.second >= 4) {
                const int rf = role_first[kv.first];
                if (kv.second < best_rc || (kv.second == best_rc && rf < best_first)) {
                    best_rc = kv.second;
                    best_first = rf;
                    init_role = kv.first;
                }
            }
        }
        if (init_role >= 0) {
            for (const auto& mk : marks) {
                if (mk.second == init_role) raw_cuts.push_back(mk.first);
            }
        } else {
            for (const auto& mk : marks) raw_cuts.push_back(mk.first);
        }
    }

    if (out_delim) *out_delim = best_delim;
    if (out_role) *out_role = init_role;

    // Convert token cuts to tile ranges [t_lo, t_hi).
    std::vector<int> tile_cuts;
    tile_cuts.push_back(0);
    if (raw_cuts.size() >= 3) {
        for (int c : raw_cuts) {
            const int tc = std::max(0, std::min(n_tiles, c / 48));
            if (tc > tile_cuts.back()) tile_cuts.push_back(tc);
        }
    } else {
        // Fallback for unstructured single-document prompts: ~24-tile (1,152-tok) blocks.
        const int step = std::min(24, max_seg_tiles);
        for (int tc = step; tc < n_tiles; tc += step) tile_cuts.push_back(tc);
    }
    if (tile_cuts.back() < n_tiles) tile_cuts.push_back(n_tiles);

    // Split overly long segments (> max_seg_tiles) and merge tiny fragments (< 4 tiles).
    for (size_t i = 0; i + 1 < tile_cuts.size(); ++i) {
        int a = tile_cuts[i];
        int b = tile_cuts[i + 1];
        if (b <= a) continue;
        if (b - a < 4 && !segs.empty() && (b - segs.back().t_lo) <= max_seg_tiles) {
            segs.back().t_hi = b;
            continue;
        }
        while (b - a > max_seg_tiles) {
            int mid = a + max_seg_tiles;
            if (best_delim >= 0) {
                for (int p = (a + max_seg_tiles) * 48; p >= (a + max_seg_tiles / 2) * 48; --p) {
                    if (p < N_pre && full_tokens[comp_start + p] == best_delim) {
                        const int st = p / 48;
                        if (st > a + 4 && st < b) { mid = st; break; }
                    }
                }
            }
            segs.push_back({a, mid});
            a = mid;
        }
        if (b > a) {
            if (b - a < 4 && !segs.empty() && (b - segs.back().t_lo) <= max_seg_tiles) {
                segs.back().t_hi = b;
            } else {
                segs.push_back({a, b});
            }
        }
    }
    return segs;
}

// Ported from nefon v0.2.5 engine.cu::photon_dsa_select_segments. Relevance-gated submodular
// greedy weighted set cover over the structural segments, with IDF^2 bigram/unigram scoring,
// Tail-of-Query Recency Salience, and persistent multi-turn coverage accounting.
std::vector<int> photon_dsa_select_segments(
    const int64_t* full_tokens, int comp_start, int N_pre,
    const int64_t* query_tokens, int query_len,
    const std::vector<uint8_t>& already_exact_tile,
    const PhotonDsaParams& p, bool is_warm_turn) {
    std::vector<int> out;
    const int budget_tiles = p.budget_tiles;
    const int n_tiles = N_pre / 48;
    if (n_tiles <= 0 || query_len <= 0 || budget_tiles <= 0) return out;

    const int max_seg_tiles = std::max(8, p.max_seg_tiles);
    const float gamma_decay = p.gamma_decay;
    const float intent_boost = p.intent_boost;
    const float stop_rem_warm = 0.22f;   // warm-path early-stop residual fraction
    const float min_gain_warm = 0.012f;  // warm-path minimum marginal gain
    const int max_coh_warm = p.max_coh;  // stop once this many coherent segments are exact
    const bool dbg = p.dbg;

    int64_t d_tok = -1, r_tok = -1;
    std::vector<PhotonDsaSegment> segs =
        photon_dsa_build_segments(full_tokens, comp_start, N_pre, max_seg_tiles, &d_tok, &r_tok);
    const int S = static_cast<int>(segs.size());
    if (S <= 0) return out;

    // 1. Isolate the CURRENT turn's query: snap start to the LAST initiating turn boundary so
    // the previous turn's assistant response never pollutes the query.
    int q_start = std::max(0, query_len - 1536);
    if (d_tok >= 0 && r_tok >= 0) {
        const int min_turn_toks = is_warm_turn ? 8 : 64;
        for (int i = query_len - 4; i >= q_start; --i) {
            if (query_tokens[i] == d_tok && query_tokens[i + 1] == r_tok) {
                const bool is_spec_sub =
                    (query_tokens[i + 2] >= 151640) || (query_tokens[i + 3] >= 151640);
                if (!is_spec_sub && (query_len - i) >= min_turn_toks) {
                    q_start = i;
                    break;
                }
            }
        }
    } else if (is_warm_turn) {
        for (int i = query_len - 8; i >= q_start; --i) {
            if (query_tokens[i] >= 151640 && query_tokens[i + 1] < 151640) {
                q_start = i;
                break;
            }
        }
    }
    const int q_win = query_len - q_start;
    const int64_t* q_ptr = query_tokens + q_start;
    // Tail-of-Query Recency Salience: the closing ~128 tokens of the active turn carry the
    // immediate command / closing schema; boosting them stops bulky middle payloads from
    // drowning out the active intent.
    const int tail_sal_start = std::max(0, q_win - 128);
    auto pack_bi = [](int64_t a, int64_t b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    };

    std::unordered_map<int64_t, int> u_idx;
    u_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::unordered_map<uint64_t, int> b_idx;
    b_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::vector<uint8_t> u_in_intent;
    std::vector<uint8_t> b_in_intent;
    for (int i = 0; i < q_win; ++i) {
        const uint8_t in_sal = (i >= tail_sal_start) ? 1u : 0u;
        auto iu = u_idx.find(q_ptr[i]);
        if (iu == u_idx.end()) {
            const int id = static_cast<int>(u_idx.size());
            u_idx[q_ptr[i]] = id;
            u_in_intent.push_back(in_sal);
        } else if (in_sal) {
            u_in_intent[iu->second] = 1u;
        }
        if (i + 1 < q_win) {
            const uint64_t bk = pack_bi(q_ptr[i], q_ptr[i + 1]);
            const uint8_t bi_sal = (i >= tail_sal_start) ? 1u : 0u;
            auto ib = b_idx.find(bk);
            if (ib == b_idx.end()) {
                const int id = static_cast<int>(b_idx.size());
                b_idx[bk] = id;
                b_in_intent.push_back(bi_sal);
            } else if (bi_sal) {
                b_in_intent[ib->second] = 1u;
            }
        }
    }
    const int QU = static_cast<int>(u_idx.size());
    const int QB = static_cast<int>(b_idx.size());
    if (QU == 0) return out;

    // 2. Segment-level postings & document frequencies in O(N).
    std::vector<int> df_u(static_cast<size_t>(QU), 0), seen_u(static_cast<size_t>(QU), -1);
    std::vector<int> df_b(static_cast<size_t>(QB), 0), seen_b(static_cast<size_t>(QB), -1);
    std::vector<std::vector<int>> seg_u(static_cast<size_t>(S)), seg_b(static_cast<size_t>(S));
    for (int s = 0; s < S; ++s) {
        const int p0 = comp_start + segs[s].t_lo * 48;
        const int p1 = comp_start + segs[s].t_hi * 48;
        auto& su = seg_u[s];
        auto& sb = seg_b[s];
        for (int p = p0; p < p1; ++p) {
            auto iu = u_idx.find(full_tokens[p]);
            if (iu != u_idx.end()) {
                const int qi = iu->second;
                if (seen_u[qi] != s) { seen_u[qi] = s; df_u[qi]++; su.push_back(qi); }
            }
            if (p + 1 < p1) {
                auto ib = b_idx.find(pack_bi(full_tokens[p], full_tokens[p + 1]));
                if (ib != b_idx.end()) {
                    const int qi = ib->second;
                    if (seen_b[qi] != s) { seen_b[qi] = s; df_b[qi]++; sb.push_back(qi); }
                }
            }
        }
    }

    // 3. Segment-level IDF^2 weights (boilerplate in >= 90% of segments gets weight 0).
    std::vector<float> w_u(static_cast<size_t>(QU), 0.0f), w_b(static_cast<size_t>(QB), 0.0f);
    const float s1 = static_cast<float>(S) + 1.0f;
    const int max_df_keep = std::max(1, static_cast<int>(0.90f * static_cast<float>(S)));
    double total_q_w = 0.0;
    for (int i = 0; i < QU; ++i) {
        if (df_u[i] > 0 && df_u[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_u[i]) + 0.5f));
            const float hdr_m = u_in_intent[i] ? intent_boost : 1.0f;
            const float needle = (u_in_intent[i] && df_u[i] <= 2) ? 4.0f : 1.0f;
            w_u[i] = v * v * hdr_m * needle;
            total_q_w += w_u[i];
        }
    }
    for (int i = 0; i < QB; ++i) {
        if (df_b[i] > 0 && df_b[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_b[i]) + 0.5f));
            const float hdr_m = b_in_intent[i] ? intent_boost : 1.0f;
            const float needle = (b_in_intent[i] && df_b[i] <= 2) ? 4.0f : 1.0f;
            w_b[i] = 2.5f * v * v * hdr_m * needle;
            total_q_w += w_b[i];
        }
    }
    if (total_q_w <= 1e-6) return out;

    // 4. Phrase-coherence per segment (normalized bigram overlap -> same-task/schema segments).
    std::vector<float> coh(static_cast<size_t>(S), 0.0f);
    float max_coh = 0.0f;
    for (int s = 0; s < S; ++s) {
        float c = 0.0f;
        for (int qi : seg_b[s]) c += w_b[qi];
        coh[s] = c;
        if (c > max_coh) max_coh = c;
    }
    std::vector<float> ncoh(static_cast<size_t>(S), 0.0f);
    for (int s = 0; s < S; ++s) ncoh[s] = (max_coh > 1e-6f) ? (coh[s] / max_coh) : 0.0f;

    // 5. Persistent coverage accounting: discount features already covered by coherent exact segments.
    std::vector<float> rem_u = w_u, rem_b = w_b;
    std::vector<uint8_t> seg_done(static_cast<size_t>(S), 0u);
    int n_already_coherent = 0;
    for (int s = 0; s < S; ++s) {
        int ex_cnt = 0;
        const int slen = segs[s].t_hi - segs[s].t_lo;
        for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) {
            if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) ++ex_cnt;
        }
        if (ex_cnt * 5 >= slen * 4) {  // >= 80% exact
            seg_done[s] = 1u;
            if (ncoh[s] >= 0.45f) {
                ++n_already_coherent;
                for (int qi : seg_u[s]) rem_u[qi] *= gamma_decay;
                for (int qi : seg_b[s]) rem_b[qi] *= gamma_decay;
            }
        }
    }

    auto sum_rem = [&]() {
        double r = 0.0;
        for (float x : rem_u) r += x;
        for (float x : rem_b) r += x;
        return r;
    };
    const double init_rem_frac = sum_rem() / total_q_w;
    if (is_warm_turn && (init_rem_frac < stop_rem_warm || n_already_coherent >= max_coh_warm)) {
        if (dbg)
            std::fprintf(stderr, "[PHOTON-DSA] warm SKIP (already covered): S=%d q_win=%d coh_exact=%d init_rem=%.3f\n",
                         S, q_win, n_already_coherent, init_rem_frac);
        return out;
    }

    // 6. Submodular greedy weighted set cover over the structural segments.
    std::vector<uint8_t> picked_tile(static_cast<size_t>(n_tiles), 0u);
    for (int t = 0; t < n_tiles; ++t)
        if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) picked_tile[t] = 1u;
    const float min_gain = is_warm_turn ? min_gain_warm : 0.008f;
    std::vector<int> chosen_segs;
    int cur_coh_cnt = n_already_coherent;
    while (static_cast<int>(out.size()) < budget_tiles) {
        if (is_warm_turn && cur_coh_cnt >= max_coh_warm) break;
        int best_s = -1;
        double best_sc = -1.0, best_raw_gain = 0.0;
        for (int s = 0; s < S; ++s) {
            if (seg_done[s]) continue;
            if (max_coh_warm > 1e-6f && ncoh[s] < 0.35f) continue;  // never burn compute on off-task segments
            int new_cnt = 0;
            for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) if (!picked_tile[t]) ++new_cnt;
            if (new_cnt <= 0) { seg_done[s] = 1u; continue; }
            if (!chosen_segs.empty() && static_cast<int>(out.size()) + new_cnt > budget_tiles + 8) continue;

            double mg = 0.0;
            for (int qi : seg_u[s]) mg += rem_u[qi];
            for (int qi : seg_b[s]) mg += rem_b[qi];
            const double nc = ncoh[s];
            const double mult = 0.15 + 2.85 * nc * nc;
            const double rec = 1.0 + 0.15 * (static_cast<double>(s) / static_cast<double>(std::max(1, S - 1)));
            const double sc = (mg * mult * rec) / std::max(8.0, static_cast<double>(new_cnt));
            if (sc > best_sc) { best_sc = sc; best_s = s; best_raw_gain = mg; }
        }
        if (best_s < 0) break;
        if (!chosen_segs.empty() && (best_raw_gain / total_q_w) < min_gain) break;
        if (is_warm_turn && chosen_segs.empty() && (best_raw_gain / total_q_w) < min_gain) break;

        seg_done[best_s] = 1u;
        chosen_segs.push_back(best_s);
        if (ncoh[best_s] >= 0.45f) ++cur_coh_cnt;
        for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi && static_cast<int>(out.size()) < budget_tiles + 8; ++t) {
            if (!picked_tile[t]) { picked_tile[t] = 1u; out.push_back(t); }
        }
        for (int qi : seg_u[best_s]) rem_u[qi] *= gamma_decay;
        for (int qi : seg_b[best_s]) rem_b[qi] *= gamma_decay;
        if (is_warm_turn && (sum_rem() / total_q_w) < stop_rem_warm) break;
    }

    if (dbg) {
        const double fin_rem = sum_rem() / total_q_w;
        std::fprintf(stderr, "[PHOTON-DSA] %s S=%d q_win=%d delim=%lld role=%lld coh_exact=%d picked_segs=%zu tiles=%zu/%d rem=%.3f->%.3f segs=[",
                     is_warm_turn ? "warm" : "cold", S, q_win,
                     static_cast<long long>(d_tok), static_cast<long long>(r_tok),
                     n_already_coherent, chosen_segs.size(), out.size(), n_tiles, init_rem_frac, fin_rem);
        for (size_t i = 0; i < chosen_segs.size(); ++i) {
            const int s = chosen_segs[i];
            std::fprintf(stderr, "%s%d(t=%d..%d,c=%.2f)", i ? "," : "", s, segs[s].t_lo, segs[s].t_hi, ncoh[s]);
        }
        std::fprintf(stderr, "]\n");
    }

    std::sort(out.begin(), out.end());
    return out;
}


static PhotonDsaConfig g_photon_dsa_cfg;
void photon_dsa_configure(const PhotonDsaConfig& cfg) { g_photon_dsa_cfg = cfg; }
const PhotonDsaConfig& photon_dsa_config() { return g_photon_dsa_cfg; }
}  // namespace strata::prefill
