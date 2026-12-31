// Opt-in lossless hybrid linear+tree speculative decoding core & standard speculative telemetry for strata-dsv41.
// Pure C++20 (zero CUDA dependencies) so host logic, statistical losslessness, and invariants unit-test cleanly on CPU.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::ds4 {

constexpr int kTreeMax = 16;   // matches ds4_kernels.cuh kWin = 16
constexpr int kTreeTopK = 4;   // top-4 candidates per DSpark Markov step
constexpr int kTreeDefaultBudget = 8;   // stays inside async_max_t = 8 zero-sync mailbox path
constexpr int kTreeMaxForkConts = 3;    // (d=0,r=1)->d1+d2, (d=1,r=1)->d2, (d=0,r=2)->d1

enum class SpecSource : uint8_t {
    ROOT = 0,
    DSPARK_SPINE = 1,
    DSPARK_FORK = 2,
    DSPARK_FORK_CONT = 3,
    SUFFIX_SPINE = 4,
    POST_FORK_SUFFIX = 5,
    SUFFIX_BRANCH = 6,
};

struct SpecTreeConfig {
    int draft_tree = 0;       // 0 = OFF (default); 1 = ON (budget 8); 2..16 = explicit max tree nodes T
    bool spec_stats = false;  // emit single-line [SPEC_STATS] JSON at request end
    bool adapt = true;        // adaptive linear-vs-tree selection (false forces branching when possible)

    bool enabled() const { return draft_tree > 0; }
    int max_budget() const {
        if (draft_tree <= 0) return 0;
        if (draft_tree == 1) return kTreeDefaultBudget;
        return std::max(2, std::min(kTreeMax, draft_tree));
    }
};

struct TreeCompGroup {
    int node = -1;            // tree node completing this compressed group
    int64_t logical_g = 0;    // logical compressed group index (p0 + depth[node]) / ratio
    int slot_src[kTreeMax];   // for s in [0..ratio-1]: <0 => pre-tree c_kv[s], >=0 => tree row index
};

struct TreeCompSchedule {
    int64_t g_pre = 0;
    int ng_tree = 0;
    TreeCompGroup groups[kTreeMax] = {};
    int node_gid[kTreeMax] = {};                 // tree node u -> temporary group index m in [0..ng_tree-1], or -1
    int8_t gmap[kTreeMax][kTreeMax] = {};        // query u, intra-tree group offset j -> physical m in [0..ng_tree-1]
    int n_anc_groups[kTreeMax] = {};             // query u -> count of intra-tree ancestor groups (ln_u - g_pre)
};

struct TreePlan16 {
    int T = 0;
    int tok[kTreeMax] = {};
    int parent[kTreeMax] = {};
    int depth[kTreeMax] = {};
    int8_t anc_list[kTreeMax][kTreeMax] = {};
    uint16_t anc_mask[kTreeMax] = {};
    SpecSource source[kTreeMax] = {};
    float draft_prob[kTreeMax] = {};
    float draft_conf[kTreeMax] = {};
    float est_reach[kTreeMax] = {};
    bool is_primary_spine[kTreeMax] = {};
    int child_count[kTreeMax] = {};
    int children[kTreeMax][kTreeMax] = {};
    int max_depth = 0;
    int max_width = 0;

    void reset(int root_tok) {
        T = 1;
        std::memset(tok, 0, sizeof(tok));
        std::memset(parent, -1, sizeof(parent));
        std::memset(depth, 0, sizeof(depth));
        std::memset(anc_list, 0, sizeof(anc_list));
        std::memset(anc_mask, 0, sizeof(anc_mask));
        std::memset(source, 0, sizeof(source));
        std::memset(draft_prob, 0, sizeof(draft_prob));
        std::memset(draft_conf, 0, sizeof(draft_conf));
        std::memset(est_reach, 0, sizeof(est_reach));
        std::memset(is_primary_spine, 0, sizeof(is_primary_spine));
        std::memset(child_count, 0, sizeof(child_count));
        std::memset(children, -1, sizeof(children));
        tok[0] = root_tok;
        parent[0] = -1;
        depth[0] = 0;
        anc_list[0][0] = 0;
        anc_mask[0] = 1u;
        source[0] = SpecSource::ROOT;
        draft_prob[0] = 1.0f;
        draft_conf[0] = 1.0f;
        est_reach[0] = 1.0f;
        is_primary_spine[0] = true;
        max_depth = 0;
        max_width = 1;
    }

    bool has_child_tok(int p, int t) const {
        if (p < 0 || p >= T) return false;
        for (int i = 0; i < child_count[p]; ++i) {
            if (tok[children[p][i]] == t) return true;
        }
        return false;
    }

    int add_node(int p, int t, SpecSource src, float prob, float conf, float reach, bool on_spine) {
        if (T <= 0 || T >= kTreeMax || p < 0 || p >= T || t < 0) return -1;
        if (has_child_tok(p, t)) return -1;
        const int u = T++;
        tok[u] = t;
        parent[u] = p;
        depth[u] = depth[p] + 1;
        source[u] = src;
        draft_prob[u] = prob;
        draft_conf[u] = conf;
        est_reach[u] = reach;
        is_primary_spine[u] = on_spine;
        children[p][child_count[p]++] = u;
        return u;
    }

    void finalize() {
        std::memset(child_count, 0, sizeof(child_count));
        std::memset(children, -1, sizeof(children));
        max_depth = 0;
        int width_at[kTreeMax] = {};
        for (int u = 0; u < T; ++u) {
            if (u == 0) {
                parent[0] = -1;
                depth[0] = 0;
                anc_list[0][0] = 0;
                anc_mask[0] = 1u;
            } else {
                const int p = parent[u];
                depth[u] = depth[p] + 1;
                for (int k = 0; k <= depth[p]; ++k) anc_list[u][k] = anc_list[p][k];
                anc_list[u][depth[u]] = (int8_t) u;
                anc_mask[u] = (uint16_t) (anc_mask[p] | (uint16_t) (1u << u));
                children[p][child_count[p]++] = u;
            }
            if (depth[u] > max_depth) max_depth = depth[u];
            if (depth[u] < kTreeMax) ++width_at[depth[u]];
        }
        max_width = 0;
        for (int d = 0; d < kTreeMax; ++d) {
            if (width_at[d] > max_width) max_width = width_at[d];
        }
    }

    bool is_linear() const {
        if (T < 1) return true;
        for (int u = 1; u < T; ++u) {
            if (parent[u] != u - 1) return false;
        }
        return true;
    }

    bool validate() const {
        if (T < 1 || T > kTreeMax) return false;
        if (parent[0] != -1 || depth[0] != 0) return false;
        for (int u = 1; u < T; ++u) {
            if (parent[u] < 0 || parent[u] >= u) return false;
            if (depth[u] != depth[parent[u]] + 1) return false;
            if (anc_list[u][0] != 0 || anc_list[u][depth[u]] != u) return false;
            for (int v = 1; v < u; ++v) {
                if (parent[v] == parent[u] && tok[v] == tok[u]) return false;
            }
        }
        return true;
    }

    double branching_factor() const {
        int internal = 0, total_children = 0;
        for (int u = 0; u < T; ++u) {
            if (child_count[u] > 0) {
                ++internal;
                total_children += child_count[u];
            }
        }
        return internal > 0 ? (double) total_children / (double) internal : 1.0;
    }

    // Build exact stateless compressor schedule for a layer with compression ratio R >= 1.
    // Every node u with (p0 + depth[u] + 1) % R == 0 completes one group in topological order 0..T-1.
    void build_comp_schedule(int64_t p0, int ratio, TreeCompSchedule& out) const {
        out = TreeCompSchedule{};
        if (ratio <= 0) return;
        out.g_pre = p0 / ratio;
        for (int u = 0; u < kTreeMax; ++u) out.node_gid[u] = -1;
        for (int u = 0; u < T; ++u) {
            const int64_t pos_u = p0 + depth[u];
            if ((pos_u + 1) % ratio == 0) {
                const int m = out.ng_tree++;
                out.node_gid[u] = m;
                TreeCompGroup& grp = out.groups[m];
                grp.node = u;
                grp.logical_g = pos_u / ratio;
                for (int s = 0; s < ratio && s < kTreeMax; ++s) {
                    const int64_t pos_s = pos_u - (int64_t) (ratio - 1 - s);
                    if (pos_s < p0) {
                        grp.slot_src[s] = -1;   // read pre-tree c_kv[s] / c_score[s]
                    } else {
                        const int d = (int) (pos_s - p0);
                        grp.slot_src[s] = (int) anc_list[u][d];
                    }
                }
            }
        }
        for (int u = 0; u < T; ++u) {
            int cnt = 0;
            for (int d = 0; d <= depth[u]; ++d) {
                const int v = (int) anc_list[u][d];
                if (out.node_gid[v] >= 0) {
                    out.gmap[u][cnt++] = (int8_t) out.node_gid[v];
                }
            }
            out.n_anc_groups[u] = cnt;
        }
    }

    // Build exact Engram look-back token sequence for tree node u along u -> parent[u] -> ... -> root -> hist_ctoks[p0-1..].
    void build_engram_chain(int u, int ngram, int64_t p0, const int32_t* hist_ctoks, int64_t hist_len,
                            const int32_t* tree_ctoks, int32_t pad_tok, int64_t* out_toks) const {
        bool blocked = false;
        int cur = u;
        int64_t hist_pos = p0 - 1;
        for (int s = 0; s < ngram; ++s) {
            int32_t c = -1;
            if (!blocked) {
                if (cur >= 0) {
                    c = tree_ctoks[cur];
                    cur = parent[cur];
                } else if (hist_pos >= 0 && hist_pos < hist_len) {
                    c = hist_ctoks[hist_pos];
                    --hist_pos;
                } else {
                    blocked = true;
                }
            }
            if (c < 0) blocked = true;
            out_toks[s] = blocked ? (int64_t) pad_tok : (int64_t) c;
        }
    }

    // Build ascending in-place ckv/ik compaction plan for accepted path[0..n_keep-1].
    // Guaranteed src_out[j] >= j for all j, so ascending copy g_pre + src_out[j] -> g_pre + j is 100% in-place safe.
    void build_kv_compaction(int64_t p0, int ratio, const int* path, int n_keep, int* src_out, int& n_out,
                             bool& needs_compact) const {
        n_out = 0;
        needs_compact = false;
        if (ratio <= 0 || n_keep <= 0) return;
        TreeCompSchedule sch;
        build_comp_schedule(p0, ratio, sch);
        for (int k = 0; k < n_keep; ++k) {
            const int u = path[k];
            const int m = sch.node_gid[u];
            if (m >= 0) {
                src_out[n_out] = m;
                if (m != n_out) needs_compact = true;
                ++n_out;
            }
        }
    }
};

// Markov-conditioned neural continuation starting from a runner-up fork (parent_depth, parent_rank).
struct DsparkForkCont {
    int parent_depth = -1;    // 0 or 1 (depth of forked token's parent in spine: 0 => child of root, 1 => child of spine[0])
    int parent_rank = -1;     // runner-up rank (1 or 2) at parent_depth
    int cont1_tok = -1;       // depth parent_depth + 1 continuation token
    float cont1_prob = 0.0f;
    float cont1_conf = 0.0f;
    int cont2_tok = -1;       // optional depth parent_depth + 2 continuation token
    float cont2_prob = 0.0f;
    float cont2_conf = 0.0f;
    bool valid = false;
};

struct DsparkTreeCand {
    int n_spine = 0;
    int spine_tok[kTreeMax][kTreeTopK] = {};
    float spine_prob[kTreeMax][kTreeTopK] = {};
    float spine_conf[kTreeMax] = {};
    int n_fork_conts = 0;
    DsparkForkCont fork_conts[kTreeMaxForkConts] = {};
};

struct TreeVerifyMeta {
    bool used_tree = false;          // true if non-linear tree was verified
    int tree_nodes = 1;
    int tree_depth = 0;
    int max_width = 1;
    double branching_factor = 1.0;
    int path_len = 1;                // accepted + 1
    int path[kTreeMax] = {};
    int primary_spine_acc = 0;
    int fork_branch_acc = 0;
    bool fork_rescued = false;
    int fork_rescue_bonus = 0;
    int acc_dspark_mtp = 0;
    int acc_dspark_fork_cont = 0;
    int acc_suffix_spine = 0;
    int acc_post_fork_suffix = 0;
    int acc_suffix_branch = 0;
    int reject_depth = -1;           // depth at which verification stopped (0..max_depth), or -1 if full-depth leaf
    float acc_top1_prob_sum = 0.0f;
    int acc_top1_prob_n = 0;
    float rej_top1_prob_sum = 0.0f;
    int rej_top1_prob_n = 0;
    float acc_conf_sum = 0.0f;
    int acc_conf_n = 0;
    float rej_conf_sum = 0.0f;
    int rej_conf_n = 0;
    double propose_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
};

// Zero-VRAM prompt/history suffix matcher supporting:
//  - extend_tail: extend primary spine beyond DSpark's 5-token block (up to T=8 on copy-edits)
//  - graft_after_fork: graft suffix-echo chains off forked runner-up nodes
//  - propose_branches: multi-branch suffix tree when DSpark is off or absent
struct SuffixMatch {
    int match_len = 0;
    int distance = 0;
    std::vector<int> continuation;
};

struct SuffixMatcher {
    static constexpr int kMaxLookback = 8192;

    // Virtual sequence is hist[0..hist.size()-1] followed by ext[0..ext_len-1].
    // Searches hist[lim .. hist.size()-2] for suffixes matching the tail of (hist + ext).
    static int get_virtual(const std::vector<int32_t>& hist, const int* ext, int ext_len, int64_t idx) {
        const int64_t hn = (int64_t) hist.size();
        if (idx < hn) return hist[(size_t) idx];
        const int64_t off = idx - hn;
        return (off >= 0 && off < ext_len) ? ext[off] : -1;
    }

    struct SuffixHit {
        int match_len = 0;
        int distance = 0;
        int cont_len = 0;
        int cont[kTreeMax] = {};
    };

    // Single backward scan over hist[lim .. hn - 2] (O(lookback) once instead of O(max_L * lookback)).
    // Tracks the best match (highest match_len, breaking ties by most recent position) per distinct first_next.
    static int find_hits(const std::vector<int32_t>& hist, const int* ext, int ext_len, int min_L, int max_L,
                         int max_cont, int max_branches, SuffixHit* out) {
        if (max_cont <= 0 || max_branches <= 0 || ext_len <= 0) return 0;
        const int cap_cont = std::min(max_cont, kTreeMax);
        const int cap_br = std::min(max_branches, 8);
        const int64_t hn = (int64_t) hist.size();
        const int64_t vn = hn + ext_len;
        if (hn < min_L + 1 || vn < min_L) return 0;
        const int eff_max_L = std::min<int>(max_L, (int) std::min<int64_t>(vn, hn));
        if (eff_max_L < min_L) return 0;

        // Preload the query suffix tail[0..eff_max_L-1] (tail[k] == virtual[vn - 1 - k]) into a small stack array.
        int tail[16];
        const int qlen = std::min(eff_max_L, 16);
        for (int k = 0; k < qlen; ++k) tail[k] = get_virtual(hist, ext, ext_len, vn - 1 - k);
        const int last_tok = tail[0];
        const int64_t lim = std::max<int64_t>(0, hn - kMaxLookback);

        SuffixHit best[8];
        int n_best = 0;
        const int32_t* hp = hist.data();

        for (int64_t pos = hn - 2; pos >= lim + min_L - 1; --pos) {
            if (hp[pos] != last_tok) continue;
            const int max_here = std::min(qlen, (int) (pos - lim + 1));
            int L = 1;
            while (L < max_here && hp[pos - L] == tail[L]) ++L;
            if (L < min_L) continue;
            const int avail = (int) std::min<int64_t>((int64_t) cap_cont, hn - 1 - pos);
            if (avail <= 0) continue;
            const int first_next = hp[pos + 1];
            if (first_next < 0) continue;

            // Check if this first_next already exists (prefer longer L; on tie, earlier-seen = more recent wins).
            int slot = -1;
            for (int i = 0; i < n_best; ++i) {
                if (best[i].cont[0] == first_next) {
                    slot = i;
                    break;
                }
            }
            if (slot >= 0) {
                if (L <= best[slot].match_len) continue;
            } else if (n_best < cap_br) {
                slot = n_best++;
            } else {
                // Replace the worst tracked branch only if this match is strictly longer.
                int worst = 0;
                for (int i = 1; i < n_best; ++i) {
                    if (best[i].match_len < best[worst].match_len ||
                        (best[i].match_len == best[worst].match_len && best[i].distance > best[worst].distance)) {
                        worst = i;
                    }
                }
                if (L <= best[worst].match_len) continue;
                slot = worst;
            }

            SuffixHit& h = best[slot];
            h.match_len = L;
            h.distance = (int) (hn - 1 - pos);
            h.cont_len = 0;
            for (int j = 0; j < avail; ++j) {
                const int nt = hp[pos + 1 + j];
                if (nt < 0) break;
                h.cont[h.cont_len++] = nt;
            }
            // Early exit if all slots are filled with maximum match length.
            if (n_best == cap_br) {
                bool all_max = true;
                for (int i = 0; i < n_best; ++i) {
                    if (best[i].match_len < qlen) {
                        all_max = false;
                        break;
                    }
                }
                if (all_max) break;
            }
        }

        // Sort descending by (match_len, -distance) so best[0] is the strongest, most recent match.
        for (int i = 1; i < n_best; ++i) {
            SuffixHit key = best[i];
            int j = i - 1;
            while (j >= 0 && (best[j].match_len < key.match_len ||
                              (best[j].match_len == key.match_len && best[j].distance > key.distance))) {
                best[j + 1] = best[j];
                --j;
            }
            best[j + 1] = key;
        }
        for (int i = 0; i < n_best; ++i) out[i] = best[i];
        return n_best;
    }

    static std::vector<SuffixMatch> find_matches(const std::vector<int32_t>& hist, const int* ext, int ext_len,
                                                 int min_L, int max_L, int max_cont, int max_branches) {
        SuffixHit hits[8];
        const int n = find_hits(hist, ext, ext_len, min_L, max_L, max_cont, max_branches, hits);
        std::vector<SuffixMatch> out;
        out.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            if (hits[i].cont_len <= 0) continue;
            SuffixMatch m;
            m.match_len = hits[i].match_len;
            m.distance = hits[i].distance;
            m.continuation.assign(hits[i].cont, hits[i].cont + hits[i].cont_len);
            out.push_back(std::move(m));
        }
        return out;
    }

    static int extend_tail(const std::vector<int32_t>& hist, const int* path, int plen, int max_add, int* out_buf,
                           int& match_len) {
        match_len = 0;
        SuffixHit hit[1];
        if (find_hits(hist, path, plen, 4, 10, max_add, 1, hit) <= 0 || hit[0].cont_len <= 0) return 0;
        match_len = hit[0].match_len;
        for (int i = 0; i < hit[0].cont_len; ++i) out_buf[i] = hit[0].cont[i];
        return hit[0].cont_len;
    }

    static int graft_after_fork(const std::vector<int32_t>& hist, const int* path, int plen, int max_add, int* out_buf,
                                int& match_len) {
        match_len = 0;
        SuffixHit hit[1];
        if (find_hits(hist, path, plen, 3, 10, max_add, 1, hit) <= 0 || hit[0].cont_len <= 0) return 0;
        match_len = hit[0].match_len;
        for (int i = 0; i < hit[0].cont_len; ++i) out_buf[i] = hit[0].cont[i];
        return hit[0].cont_len;
    }

    static std::vector<SuffixMatch> propose_branches(const std::vector<int32_t>& hist, int y, int max_branches,
                                                     int max_len) {
        return find_matches(hist, &y, 1, 5, 10, max_len, max_branches);
    }

    static float match_prior(int match_len, int step_idx) {
        float base = 0.60f;
        if (match_len >= 8) base = 0.94f;
        else if (match_len >= 6) base = 0.88f;
        else if (match_len >= 5) base = 0.82f;
        else if (match_len >= 4) base = 0.74f;
        else if (match_len >= 3) base = 0.62f;
        float p = base * std::pow(0.96f, (float) step_idx);
        return std::max(0.10f, std::min(0.96f, p));
    }
};

// Online linear-slope cost estimator: models verify_ms(T, is_tree) = base_ms + slope_ms * (T - 1) + tree_ovh_ms * is_tree.
// Automatically adapts across RTX 3090, Tesla V100, and different VRAM/RAM MoE ratios.
struct SpecCostModel {
    // Realistic warm priors for MoE RAM-streaming decode:
    // base T=1 ~52 ms, incremental cost per extra sequential token ~16 ms, tree kernel overhead ~0.25 ms, draft ~18 ms.
    double base_ms = 52.0;
    double slope_ms = 16.0;
    double tree_ovh_ms = 1.5;
    double draft_ms = 18.0;
    double obs_t1 = 0.0;
    int obs_lin_n = 0;
    int obs_tree_n = 0;
    double sum_w = 0.0, sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_xy = 0.0;
    int reg_n = 0;

    double predict_verify_ms(int T, bool is_tree, int n_forks = 0) const {
        const double t = std::max(1, T);
        // MoE RAM-streaming marginal cost is slightly flatter at small T (GPU overlap) and full slope at large T.
        const double raw_extra = std::max(0.0, t - 1.0);
        const double small_extra = std::min(raw_extra, 3.0) * 0.90;
        const double large_extra = std::max(0.0, raw_extra - 3.0) * 1.00;
        const double eff_extra = std::max(0.0, small_extra + large_extra - 0.15 * (double) std::max(0, n_forks));
        return std::max(1.0, base_ms + slope_ms * eff_extra + (is_tree ? tree_ovh_ms : 0.0));
    }

    double predict_round_ms(int T, bool is_tree, bool has_draft, int n_forks = 0) const {
        return predict_verify_ms(T, is_tree, n_forks) + (has_draft ? draft_ms : 0.0);
    }

    void observe_draft(double ms) {
        if (ms > 0.05 && ms < 200.0) {
            draft_ms = 0.85 * draft_ms + 0.15 * ms;
        }
    }

    void observe_verify(int T, bool is_tree, double ms) {
        if (T < 1 || T > kTreeMax || ms <= 0.1 || ms > 2000.0) return;
        const double x = (double) (T - 1);
        // Reject severe cold-cache / page-fault spikes once warmed up so they never poison slope_ms.
        if (obs_lin_n >= 4 && ms > (base_ms + slope_ms * x) * 2.5) return;
        if (!is_tree) {
            if (T == 1) {
                obs_t1 = (obs_t1 <= 0.0) ? ms : (0.85 * obs_t1 + 0.15 * ms);
                base_ms = 0.80 * base_ms + 0.20 * obs_t1;
            }
            // Online damped regression over linear rounds
            constexpr double decay = 0.90;
            sum_w = sum_w * decay + 1.0;
            sum_x = sum_x * decay + x;
            sum_y = sum_y * decay + ms;
            sum_xx = sum_xx * decay + x * x;
            sum_xy = sum_xy * decay + x * ms;
            ++reg_n;
            const double denom = sum_w * sum_xx - sum_x * sum_x;
            if (reg_n >= 6 && denom > 1.0) {
                const double s = (sum_w * sum_xy - sum_x * sum_y) / denom;
                const double b = (sum_y - s * sum_x) / sum_w;
                if (b > 2.0 && b < 500.0 && s >= 0.05 && s < b * 0.85) {
                    base_ms = 0.80 * base_ms + 0.20 * b;
                    slope_ms = 0.80 * slope_ms + 0.20 * s;
                }
            }
            ++obs_lin_n;
        } else {
            const double pred_lin = base_ms + slope_ms * x;
            const double ovh = std::max(0.0, std::min(5.0, ms - pred_lin));
            tree_ovh_ms = (obs_tree_n == 0) ? ovh : (0.85 * tree_ovh_ms + 0.15 * ovh);
            ++obs_tree_n;
        }
    }
};

// Confidence-shaped expected-gain knapsack builder:
// Combines DSpark primary spine + suffix tail extension + sparse high-entropy runner-up forks +
// Markov-conditioned neural fork continuations + post-fork suffix-echo chain grafting.
// Strictly preserves linear fast path on high-confidence / copy-edit rounds and never undercuts stock linear spine.
inline TreePlan16 build_hybrid_spec_tree(int y, int room, const DsparkTreeCand& cand,
                                         const std::vector<int32_t>& hist, const SpecTreeConfig& cfg,
                                         const SpecCostModel& cost, float conf_min, float cum_min,
                                         float temperature, bool allow_suffix) {
    TreePlan16 best;
    best.reset(y);
    const int max_t = std::min(cfg.max_budget(), std::max(1, room));
    if (max_t <= 1) {
        best.finalize();
        return best;
    }

    const bool sampled = temperature > 0.0f;
    // Use uninflated probabilities (exact softmax + calibrated confidence) so sampled mode never over-forks on low-mass tails.
    const float temp_boost = 1.0f;

    // Candidate node pool (prefix-closed DAG/tree rooted at node 0).
    struct PoolNode {
        int parent = -1;   // index into pool
        int tok = -1;
        int depth = 0;
        SpecSource src = SpecSource::ROOT;
        float prob = 1.0f;
        float conf = 1.0f;
        float edge_p = 1.0f;
        float reach = 1.0f;
        bool on_spine = false;
        bool selected = false;
        int plan_idx = -1;
    };

    std::vector<PoolNode> pool;
    pool.reserve(64);
    pool.push_back(PoolNode{-1, y, 0, SpecSource::ROOT, 1.0f, 1.0f, 1.0f, 1.0f, true, true, 0});

    auto add_pool = [&](int p_idx, int tok_id, SpecSource src, float prob, float conf, float edge_p,
                        bool on_spine) -> int {
        if (p_idx < 0 || p_idx >= (int) pool.size() || tok_id < 0) return -1;
        if (pool[(size_t) p_idx].depth + 1 >= room) return -1;
        for (const auto& q : pool) {
            if (q.parent == p_idx && q.tok == tok_id) return -1;
        }
        PoolNode n;
        n.parent = p_idx;
        n.tok = tok_id;
        n.depth = pool[(size_t) p_idx].depth + 1;
        n.src = src;
        n.prob = prob;
        n.conf = conf;
        n.edge_p = std::max(0.01f, std::min(0.99f, edge_p));
        n.reach = pool[(size_t) p_idx].reach * n.edge_p;
        n.on_spine = on_spine;
        pool.push_back(n);
        return (int) pool.size() - 1;
    };

    const bool has_dspark = cand.n_spine > 0;
    std::vector<int> spine_pool_idx;
    std::vector<int> spine_path_toks;
    spine_path_toks.push_back(y);
    int stock_lin_k = 1;   // number of nodes (incl. root) stock linear DSpark would propose

    if (has_dspark) {
        // 1. Primary DSpark spine (depth 1..cand.n_spine)
        int cur_p = 0;
        float cum_conf = 1.0f;
        bool stock_alive = true;
        for (int d = 0; d < cand.n_spine && d < max_t - 1; ++d) {
            const int t0 = cand.spine_tok[d][0];
            if (t0 < 0) break;
            const float p0 = std::max(0.01f, std::min(0.99f, cand.spine_prob[d][0]));
            const float c0 = std::max(0.01f, std::min(0.99f, cand.spine_conf[d]));
            cum_conf *= c0;
            if (stock_alive && c0 >= conf_min && (cum_min <= 0.0f || cum_conf >= cum_min)) {
                ++stock_lin_k;
            } else {
                stock_alive = false;
            }
            // Blend DSpark's calibrated confidence head with exact softmax prob (no artificial sampled haircut).
            const float edge = 0.60f * c0 + 0.40f * p0;
            // Match stock DSpark spine cutoff on depth >= 1 (never bloat verify windows with sub-conf_min DSpark drafts;
            // keep depth 0 even below conf_min only to evaluate sparse high-entropy rescue forks).
            if (d > 0 && cfg.adapt && !stock_alive) break;
            const int idx = add_pool(cur_p, t0, SpecSource::DSPARK_SPINE, p0, c0, edge, true);
            if (idx < 0) break;
            spine_pool_idx.push_back(idx);
            spine_path_toks.push_back(t0);
            cur_p = idx;
        }

        // 2. Suffix-echo tail extension off primary spine (extends 5-token DSpark up to max_t - 1 on copy-edits!)
        if (allow_suffix && !spine_pool_idx.empty() && (int) spine_path_toks.size() < max_t) {
            int tail_ext[kTreeMax];
            int tail_L = 0;
            const int rem = max_t - (int) spine_path_toks.size();
            const int tail_n = SuffixMatcher::extend_tail(hist, spine_path_toks.data(), (int) spine_path_toks.size(),
                                                          rem, tail_ext, tail_L);
            if (tail_n > 0) {
                int tp = spine_pool_idx.back();
                for (int j = 0; j < tail_n; ++j) {
                    const float ep = SuffixMatcher::match_prior(tail_L, j);
                    tp = add_pool(tp, tail_ext[j], SpecSource::SUFFIX_SPINE, ep, ep, ep, true);
                    if (tp < 0) break;
                }
            }
        }

        // 3. Sparse high-entropy runner-up forks off spine nodes (depth d = 0..min(3, n_spine-1))
        //    + Markov-conditioned neural continuations + Post-fork suffix-echo chain grafting!
        const int max_fork_depth = std::min((int) spine_pool_idx.size(), 4);
        for (int d = 0; d < max_fork_depth; ++d) {
            const int parent_pool = (d == 0) ? 0 : spine_pool_idx[(size_t) (d - 1)];
            const float p_top1 = std::max(0.01f, std::min(0.99f, cand.spine_prob[d][0]));
            const float c_top1 = std::max(0.01f, std::min(0.99f, cand.spine_conf[d]));
            // High-confidence edit protection: skip forking when top-1 is locked in (unless adapt==false).
            if (cfg.adapt && p_top1 >= 0.90f && c_top1 >= 0.88f) continue;

            // Residual mass available to runner-ups at this position.
            const float p_spine_edge = pool[(size_t) spine_pool_idx[(size_t) d]].edge_p;
            const float rem_mass = std::max(0.02f, 1.0f - p_spine_edge);
            const float denom_prob = std::max(0.02f, 1.0f - p_top1);
            const float scale = std::min(1.5f, rem_mass / denom_prob) * temp_boost;
            float used_rem = 0.0f;

            for (int r = 1; r < kTreeTopK; ++r) {
                const int ft = cand.spine_tok[d][r];
                if (ft < 0) continue;
                const float fp = cand.spine_prob[d][r];
                if (cfg.adapt && fp < (sampled ? 0.18f : 0.20f)) continue;
                const float rem_left = std::max(0.0f, rem_mass - used_rem);
                const float edge_f = std::min(rem_left, std::min(rem_mass * 0.85f, fp * scale));
                if (cfg.adapt && edge_f < 0.16f) continue;
                if (edge_f <= 0.0f) continue;
                used_rem += edge_f;

                const int fidx = add_pool(parent_pool, ft, SpecSource::DSPARK_FORK, fp, edge_f, edge_f, false);
                if (fidx < 0) continue;

                // 3a. Post-fork suffix-echo chain grafting off this runner-up fork!
                bool has_suffix_graft = false;
                if (allow_suffix) {
                    int fpath[kTreeMax];
                    int flen = 0;
                    for (int k = 0; k <= d; ++k) fpath[flen++] = spine_path_toks[(size_t) k];
                    fpath[flen++] = ft;
                    int graft[kTreeMax];
                    int graft_L = 0;
                    const int max_g = std::min(3, max_t - 1 - (d + 1));
                    const int graft_n =
                        (max_g > 0) ? SuffixMatcher::graft_after_fork(hist, fpath, flen, max_g, graft, graft_L) : 0;
                    if (graft_n > 0) {
                        int gp = fidx;
                        for (int j = 0; j < graft_n; ++j) {
                            const float ep = SuffixMatcher::match_prior(graft_L, j);
                            gp = add_pool(gp, graft[j], SpecSource::POST_FORK_SUFFIX, ep, ep, ep, false);
                            if (gp < 0) break;
                            has_suffix_graft = true;
                        }
                    }
                }

                // 3b. Markov-conditioned neural fork continuation (0 extra DSpark layers!)
                for (int fc = 0; fc < cand.n_fork_conts; ++fc) {
                    const auto& c = cand.fork_conts[fc];
                    if (!c.valid || c.parent_depth != d || c.parent_rank != r) continue;
                    if (c.cont1_tok >= 0) {
                        const float ep1 = 0.60f * std::max(0.01f, c.cont1_conf) + 0.40f * std::max(0.01f, c.cont1_prob);
                        const int c1 = add_pool(fidx, c.cont1_tok, SpecSource::DSPARK_FORK_CONT, c.cont1_prob,
                                                c.cont1_conf, ep1, false);
                        if (c1 >= 0 && c.cont2_tok >= 0 && !has_suffix_graft) {
                            const float ep2 =
                                0.60f * std::max(0.01f, c.cont2_conf) + 0.40f * std::max(0.01f, c.cont2_prob);
                            add_pool(c1, c.cont2_tok, SpecSource::DSPARK_FORK_CONT, c.cont2_prob, c.cont2_conf, ep2,
                                     false);
                        }
                    }
                }
            }
        }
    } else if (allow_suffix) {
        // Suffix-only multi-branch tree when DSpark is off/absent.
        auto branches = SuffixMatcher::propose_branches(hist, y, 3, max_t - 1);
        for (size_t b = 0; b < branches.size(); ++b) {
            const auto& br = branches[b];
            const bool is_main = (b == 0);
            int cur_p = 0;
            for (size_t j = 0; j < br.continuation.size(); ++j) {
                float ep = SuffixMatcher::match_prior(br.match_len, (int) j);
                if (!is_main && j == 0) ep *= (b == 1 ? 0.45f : 0.25f);
                cur_p = add_pool(cur_p, br.continuation[j],
                                 is_main ? SpecSource::SUFFIX_SPINE : SpecSource::SUFFIX_BRANCH, ep, ep, ep, is_main);
                if (cur_p < 0) break;
            }
        }
    }

    // 4. Lookahead prefix-closed Expected-Gain Knapsack selection:
    //    Scores each eligible node i by max average reach/node across its descendant sub-chain (len 1..3),
    //    so runner-up forks with high-confidence Markov continuations or post-fork suffix grafts are properly valued.
    std::vector<int> order;
    order.reserve((size_t) max_t);
    order.push_back(0);
    bool picked_fork = false;

    auto chain_avg_gain = [&](int i, int rem_slots) -> float {
        float best_avg = pool[(size_t) i].reach;
        float sum = pool[(size_t) i].reach;
        int cur = i;
        for (int len = 2; len <= std::min(3, rem_slots); ++len) {
            int best_ch = -1;
            float best_ch_r = 0.0f;
            for (int c = 1; c < (int) pool.size(); ++c) {
                if (!pool[(size_t) c].selected && pool[(size_t) c].parent == cur && pool[(size_t) c].reach > best_ch_r) {
                    best_ch_r = pool[(size_t) c].reach;
                    best_ch = c;
                }
            }
            if (best_ch < 0) break;
            sum += best_ch_r;
            best_avg = std::max(best_avg, sum / (float) len);
            cur = best_ch;
        }
        return best_avg;
    };

    // Preserve the stock DSpark linear spine (conf >= conf_min) first when stock_lin_k >= 2 so we never
    // undercut stock linear acceptance on code/agentic/edit workloads; then use remaining slots up to max_t
    // for suffix tail extension and high-value sparse forks!
    if (cfg.adapt && has_dspark && stock_lin_k >= 2) {
        for (int s = 0; s < stock_lin_k - 1 && s < (int) spine_pool_idx.size() && (int) order.size() < max_t; ++s) {
            const int idx = spine_pool_idx[(size_t) s];
            pool[(size_t) idx].selected = true;
            order.push_back(idx);
        }
    }

    while ((int) order.size() < max_t) {
        const int rem_slots = max_t - (int) order.size();
        int best_i = -1;
        float best_r = -1.0f;
        for (int i = 1; i < (int) pool.size(); ++i) {
            const auto& nd = pool[(size_t) i];
            if (nd.selected) continue;
            if (!pool[(size_t) nd.parent].selected) continue;
            float score = chain_avg_gain(i, rem_slots);
            if (!cfg.adapt && !picked_fork && !nd.on_spine && (int) order.size() >= 2) {
                score += 10.0f;   // force at least one fork in non-adaptive parity/stress mode
            }
            if (score > best_r) {
                best_r = score;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        pool[(size_t) best_i].selected = true;
        if (!pool[(size_t) best_i].on_spine) picked_fork = true;
        order.push_back(best_i);
    }

    // Evaluate expected tok/ms for every prefix size k = 1..order.size(), plus pure-linear comparison.
    // DSpark draft_ms is already sunk for this round, so include has_dspark consistently for k = 1..max_t.
    const double plain_rate = 1.0 / cost.predict_round_ms(1, false, has_dspark, 0);
    int best_k = 1;
    double best_rate = plain_rate;
    double cum_exp = 1.0;
    bool prefix_has_fork = false;
    int prefix_forks = 0;

    // Pure-linear prefix comparison (never undercutting stock_lin_k when stock_lin_k >= 2).
    double best_lin_rate = plain_rate;
    int best_lin_k = 1;
    {
        double lin_exp = 1.0;
        int lin_k = 1;
        for (int i = 1; i < (int) pool.size() && lin_k < max_t; ++i) {
            if (!pool[(size_t) i].on_spine) continue;
            lin_exp += (double) pool[(size_t) i].reach;
            ++lin_k;
            const double r = lin_exp / cost.predict_round_ms(lin_k, false, has_dspark, 0);
            if (lin_k == stock_lin_k && stock_lin_k >= 2) {
                // Anchor linear baseline at stock_lin_k so suffix tail extension competes fairly against it.
                best_lin_rate = r;
                best_lin_k = lin_k;
            } else if (lin_k > stock_lin_k && r > best_lin_rate) {
                best_lin_rate = r;
                best_lin_k = lin_k;
            } else if (stock_lin_k <= 1 && r > best_lin_rate) {
                best_lin_rate = r;
                best_lin_k = lin_k;
            }
        }
    }

    for (int k = 2; k <= (int) order.size(); ++k) {
        const auto& nd = pool[(size_t) order[(size_t) (k - 1)]];
        cum_exp += (double) nd.reach;
        if (!nd.on_spine) {
            prefix_has_fork = true;
            ++prefix_forks;
        }
        const double rate = cum_exp / cost.predict_round_ms(k, prefix_has_fork, has_dspark, prefix_forks);
        if (k >= stock_lin_k && rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }

    // Low-confidence plain fallback discipline: when stock DSpark would skip (stock_lin_k <= 1),
    // never emit a weak low-confidence linear chain; only override plain T=1 when a branched rescue tree
    // strictly beats plain T=1 by >= 12% (or when suffix-only has a strong match).
    bool emit_pure_linear = false;
    if (cfg.adapt) {
        if (has_dspark && stock_lin_k <= 1) {
            bool best_has_fork = false;
            for (int k = 1; k < best_k; ++k) {
                if (!pool[(size_t) order[(size_t) k]].on_spine) {
                    best_has_fork = true;
                    break;
                }
            }
            if (!best_has_fork || best_rate < plain_rate * 1.08) {
                best_k = 1;
                emit_pure_linear = false;
            }
        } else if (best_lin_rate >= best_rate * 0.995) {
            emit_pure_linear = true;
        }
    } else if ((int) order.size() >= 3) {
        // Non-adaptive test mode: include at least up to the forced fork.
        best_k = std::max(best_k, std::min((int) order.size(), std::min(max_t, 6)));
    }

    best.reset(y);
    if (emit_pure_linear) {
        int cur_p = 0;
        int added = 1;
        for (int i = 1; i < (int) pool.size() && added < best_lin_k; ++i) {
            const auto& nd = pool[(size_t) i];
            if (!nd.on_spine) continue;
            const int u = best.add_node(cur_p, nd.tok, nd.src, nd.prob, nd.conf, nd.reach, true);
            if (u < 0) break;
            cur_p = u;
            ++added;
        }
    } else {
        pool[0].plan_idx = 0;
        for (int k = 1; k < best_k; ++k) {
            auto& nd = pool[(size_t) order[(size_t) k]];
            const int p_plan = pool[(size_t) nd.parent].plan_idx;
            if (p_plan < 0) continue;
            nd.plan_idx = best.add_node(p_plan, nd.tok, nd.src, nd.prob, nd.conf, nd.reach, nd.on_spine);
        }
    }

    best.finalize();
    return best;
}

// 100% lossless direct-target-draw tree walk (works identically for greedy argmax and exact sampled draws).
// When target_draws[u] is drawn from node u's exact target distribution using Philox(seed, counter + depth[u]),
// this achieves the exact theoretical upper bound sum_{c in children(u)} p_u(c) AND bit-identical T=1 parity.
inline void verify_tree_direct(const TreePlan16& plan, const int* target_draws, int& accepted, int& next_tok,
                               std::vector<int>& emitted, TreeVerifyMeta& meta) {
    emitted.clear();
    meta = TreeVerifyMeta{};
    meta.used_tree = !plan.is_linear();
    meta.tree_nodes = plan.T;
    meta.tree_depth = plan.max_depth;
    meta.max_width = plan.max_width;
    meta.branching_factor = plan.branching_factor();

    int u = 0;
    meta.path[0] = 0;
    meta.path_len = 1;
    accepted = 0;

    auto attrib_source = [&](SpecSource s) {
        switch (s) {
        case SpecSource::DSPARK_SPINE:
        case SpecSource::DSPARK_FORK: ++meta.acc_dspark_mtp; break;
        case SpecSource::DSPARK_FORK_CONT: ++meta.acc_dspark_fork_cont; break;
        case SpecSource::SUFFIX_SPINE: ++meta.acc_suffix_spine; break;
        case SpecSource::POST_FORK_SUFFIX: ++meta.acc_post_fork_suffix; break;
        case SpecSource::SUFFIX_BRANCH: ++meta.acc_suffix_branch; break;
        default: break;
        }
    };

    for (;;) {
        const int draw = target_draws[u];
        int matched = -1;
        int spine_child = -1;
        for (int ci = 0; ci < plan.child_count[u]; ++ci) {
            const int c = plan.children[u][ci];
            if (plan.is_primary_spine[c]) spine_child = c;
            if (plan.tok[c] == draw) {
                matched = c;
            }
        }
        if (matched < 0) {
            // Rejection (or leaf reached)
            if (plan.child_count[u] > 0) {
                meta.reject_depth = plan.depth[u];
                if (spine_child >= 0 && plan.source[spine_child] == SpecSource::DSPARK_SPINE) {
                    meta.rej_top1_prob_sum += plan.draft_prob[spine_child];
                    ++meta.rej_top1_prob_n;
                    meta.rej_conf_sum += plan.draft_conf[spine_child];
                    ++meta.rej_conf_n;
                }
            }
            next_tok = draw;
            emitted.push_back(draw);
            break;
        }

        // Accepted child `matched`
        if (plan.is_primary_spine[matched]) {
            ++meta.primary_spine_acc;
            if (plan.source[matched] == SpecSource::DSPARK_SPINE) {
                meta.acc_top1_prob_sum += plan.draft_prob[matched];
                ++meta.acc_top1_prob_n;
                meta.acc_conf_sum += plan.draft_conf[matched];
                ++meta.acc_conf_n;
            }
        } else {
            ++meta.fork_branch_acc;
            if (!meta.fork_rescued && spine_child >= 0) {
                // Primary spine child at this node was rejected, and a forked sibling rescued the round!
                meta.fork_rescued = true;
                if (plan.source[spine_child] == SpecSource::DSPARK_SPINE) {
                    meta.rej_top1_prob_sum += plan.draft_prob[spine_child];
                    ++meta.rej_top1_prob_n;
                    meta.rej_conf_sum += plan.draft_conf[spine_child];
                    ++meta.rej_conf_n;
                }
            }
            if (meta.fork_rescued) ++meta.fork_rescue_bonus;
        }
        attrib_source(plan.source[matched]);
        emitted.push_back(plan.tok[matched]);
        meta.path[meta.path_len++] = matched;
        ++accepted;
        u = matched;
    }
}

// Standalone exact multi-child Leviathan residual tree rejection sampling (for pure-CPU 400K-trial chi2 proofs).
// At each node u with distinct children c_0..c_{C-1} and draft distribution q_u:
// Sequentially test children c_i against residual distribution p_res: accept c_i with prob min(1, p_res(c_i) / q_u(c_i))
// (or with one-hot primary + residual sibling fallback, matching exact sum_i p_u(c_i)).
// On rejection of all children, sample bonus token from normalized residual p_res.
template <typename RngUniform>
inline void verify_tree_leviathan_cpu(const TreePlan16& plan, const std::vector<std::vector<double>>& target_p,
                                      RngUniform&& u01, int& accepted, int& next_tok, std::vector<int>& emitted) {
    emitted.clear();
    accepted = 0;
    int u = 0;
    for (;;) {
        const auto& p = target_p[(size_t) u];
        const int V = (int) p.size();
        // Sequential one-hot residual coupling over distinct children c_0, c_1, ...:
        // Step i tests child c_i against current residual mass p_res:
        //   accept prob = p_res(c_i) / Z_res.
        //   if rejected, zero out c_i from p_res and renormalize Z_res -= p_res(c_i).
        // Exact algebra: Pr(accept c_i) = p(c_i), Pr(emit x not in children) = p(x) IDENTICALLY!
        std::vector<double> pres = p;
        double z = 0.0;
        for (int v = 0; v < V; ++v) z += pres[(size_t) v];
        int matched = -1;
        for (int ci = 0; ci < plan.child_count[u]; ++ci) {
            const int c = plan.children[u][ci];
            const int ct = plan.tok[c];
            if (ct < 0 || ct >= V || z <= 0.0) continue;
            const double pc = pres[(size_t) ct];
            if (pc > 0.0 && u01() * z < pc) {
                matched = c;
                break;
            }
            z -= pc;
            pres[(size_t) ct] = 0.0;
        }
        if (matched >= 0) {
            emitted.push_back(plan.tok[matched]);
            ++accepted;
            u = matched;
            continue;
        }
        // Sample bonus from normalized residual pres
        const double r = u01() * std::max(z, 1e-18);
        double cum = 0.0;
        int pick = V - 1;
        for (int v = 0; v < V; ++v) {
            if (pres[(size_t) v] <= 0.0) continue;
            pick = v;
            cum += pres[(size_t) v];
            if (r < cum) break;
        }
        next_tok = pick;
        emitted.push_back(pick);
        break;
    }
}

// Standard speculative decoding telemetry contract.
// Zero hot-path overhead when disabled; single-line [SPEC_STATS] JSON output when enabled.
struct SpecTreeTelemetry {
    int64_t verify_rounds = 0;
    int64_t plain_rounds = 0;
    int64_t draft_tokens_proposed = 0;
    int64_t draft_tokens_accepted = 0;

    // Accept streak histogram: 0, 1, 2, 3, 4-5, 6-8, 9-12, 13-15, 16+
    static constexpr int kStreakBuckets = 9;
    int64_t accept_streak_hist[kStreakBuckets] = {};
    int max_accept_streak = 0;
    std::vector<int> streak_samples;   // exact p50/p90 across rounds

    int64_t linear_rounds = 0;
    int64_t tree_rounds = 0;
    int64_t cond_loop_rounds = 0;
    int64_t linear_accepted = 0;
    int64_t tree_accepted = 0;

    int64_t sum_tree_nodes = 0;
    int64_t sum_tree_depth = 0;
    double sum_branching_factor = 0.0;
    int max_branching_width = 0;

    int64_t primary_spine_accepted = 0;
    int64_t fork_branch_accepted = 0;
    int64_t fork_rescue_rounds = 0;
    int64_t fork_rescue_bonus_tokens = 0;

    int64_t accepted_dspark_mtp = 0;
    int64_t accepted_dspark_fork_cont = 0;
    int64_t accepted_suffix_spine = 0;
    int64_t accepted_post_fork_suffix_graft = 0;
    int64_t accepted_suffix_branch = 0;

    int64_t reject_depth_hist[kTreeMax] = {};

    double top1_prob_acc_sum = 0.0;
    int64_t top1_prob_acc_n = 0;
    double top1_prob_rej_sum = 0.0;
    int64_t top1_prob_rej_n = 0;
    double conf_acc_sum = 0.0;
    int64_t conf_acc_n = 0;
    double conf_rej_sum = 0.0;
    int64_t conf_rej_n = 0;

    double propose_ms_sum = 0.0;
    double verify_ms_sum = 0.0;
    double commit_ms_sum = 0.0;

    void reset() { *this = SpecTreeTelemetry{}; }

    static int streak_bucket(int s) {
        if (s <= 0) return 0;
        if (s == 1) return 1;
        if (s == 2) return 2;
        if (s == 3) return 3;
        if (s <= 5) return 4;
        if (s <= 8) return 5;
        if (s <= 12) return 6;
        if (s <= 15) return 7;
        return 8;
    }

    void record_plain(double step_ms) {
        ++plain_rounds;
        verify_ms_sum += step_ms;
    }

    void record_round(int proposed, int accepted, const TreeVerifyMeta& m) {
        ++verify_rounds;
        draft_tokens_proposed += proposed;
        draft_tokens_accepted += accepted;
        ++accept_streak_hist[streak_bucket(accepted)];
        if (accepted > max_accept_streak) max_accept_streak = accepted;
        streak_samples.push_back(accepted);

        if (m.used_tree) {
            ++tree_rounds;
            tree_accepted += accepted;
            sum_tree_nodes += m.tree_nodes;
            sum_tree_depth += m.tree_depth;
            sum_branching_factor += m.branching_factor;
            if (m.max_width > max_branching_width) max_branching_width = m.max_width;
        } else {
            ++linear_rounds;
            linear_accepted += accepted;
            sum_tree_nodes += m.tree_nodes;
            sum_tree_depth += m.tree_depth;
            sum_branching_factor += 1.0;
            if (1 > max_branching_width) max_branching_width = 1;
        }

        primary_spine_accepted += m.primary_spine_acc;
        fork_branch_accepted += m.fork_branch_acc;
        if (m.fork_rescued) {
            ++fork_rescue_rounds;
            fork_rescue_bonus_tokens += m.fork_rescue_bonus;
        }

        accepted_dspark_mtp += m.acc_dspark_mtp;
        accepted_dspark_fork_cont += m.acc_dspark_fork_cont;
        accepted_suffix_spine += m.acc_suffix_spine;
        accepted_post_fork_suffix_graft += m.acc_post_fork_suffix;
        accepted_suffix_branch += m.acc_suffix_branch;

        if (m.reject_depth >= 0 && m.reject_depth < kTreeMax) ++reject_depth_hist[m.reject_depth];

        top1_prob_acc_sum += m.acc_top1_prob_sum;
        top1_prob_acc_n += m.acc_top1_prob_n;
        top1_prob_rej_sum += m.rej_top1_prob_sum;
        top1_prob_rej_n += m.rej_top1_prob_n;
        conf_acc_sum += m.acc_conf_sum;
        conf_acc_n += m.acc_conf_n;
        conf_rej_sum += m.rej_conf_sum;
        conf_rej_n += m.rej_conf_n;

        propose_ms_sum += m.propose_ms;
        verify_ms_sum += m.verify_ms;
        commit_ms_sum += m.commit_ms;
    }

    int percentile_streak(double q) const {
        if (streak_samples.empty()) return 0;
        std::vector<int> s = streak_samples;
        std::sort(s.begin(), s.end());
        const size_t idx = std::min(s.size() - 1, (size_t) std::floor(q * (double) (s.size() - 1)));
        return s[idx];
    }

    std::string format_json(double tok_per_s, double ttft_ms) const {
        const double vr = verify_rounds > 0 ? (double) verify_rounds : 1.0;
        const double mean_acc = verify_rounds > 0 ? (double) draft_tokens_accepted / vr : 0.0;
        const double acc_rate =
            draft_tokens_proposed > 0 ? (double) draft_tokens_accepted / (double) draft_tokens_proposed : 0.0;
        const double mean_lin = linear_rounds > 0 ? (double) linear_accepted / (double) linear_rounds : 0.0;
        const double mean_tree = tree_rounds > 0 ? (double) tree_accepted / (double) tree_rounds : 0.0;
        const double mean_nodes = verify_rounds > 0 ? (double) sum_tree_nodes / vr : 0.0;
        const double mean_depth = verify_rounds > 0 ? (double) sum_tree_depth / vr : 0.0;
        const double mean_bf = verify_rounds > 0 ? sum_branching_factor / vr : 0.0;
        const double p_acc = top1_prob_acc_n > 0 ? top1_prob_acc_sum / (double) top1_prob_acc_n : 0.0;
        const double p_rej = top1_prob_rej_n > 0 ? top1_prob_rej_sum / (double) top1_prob_rej_n : 0.0;
        const double c_acc = conf_acc_n > 0 ? conf_acc_sum / (double) conf_acc_n : 0.0;
        const double c_rej = conf_rej_n > 0 ? conf_rej_sum / (double) conf_rej_n : 0.0;
        const double avg_prop = verify_rounds > 0 ? propose_ms_sum / vr : 0.0;
        const double avg_ver = (verify_rounds + plain_rounds) > 0
                                   ? verify_ms_sum / (double) (verify_rounds + plain_rounds)
                                   : 0.0;
        const double avg_com = verify_rounds > 0 ? commit_ms_sum / vr : 0.0;

        char buf[4096];
        std::snprintf(
            buf, sizeof(buf),
            "{\"verify_rounds\":%lld,\"plain_rounds\":%lld,\"draft_tokens_proposed\":%lld,"
            "\"draft_tokens_accepted\":%lld,\"mean_accepted_per_round\":%.4f,\"acceptance_rate\":%.4f,"
            "\"mean_accept_streak\":%.4f,\"p50_accept_streak\":%d,\"p90_accept_streak\":%d,"
            "\"max_accept_streak\":%d,"
            "\"accept_streak_hist\":{\"0\":%lld,\"1\":%lld,\"2\":%lld,\"3\":%lld,\"4-5\":%lld,"
            "\"6-8\":%lld,\"9-12\":%lld,\"13-15\":%lld,\"16+\":%lld},"
            "\"linear_rounds\":%lld,\"tree_rounds\":%lld,\"cond_loop_rounds\":%lld,"
            "\"mean_accepted_linear_round\":%.4f,\"mean_accepted_tree_round\":%.4f,"
            "\"mean_tree_nodes\":%.4f,\"mean_tree_depth\":%.4f,\"mean_branching_factor\":%.4f,"
            "\"max_branching_width\":%d,"
            "\"primary_spine_accepted\":%lld,\"fork_branch_accepted\":%lld,"
            "\"fork_rescue_rounds\":%lld,\"fork_rescue_bonus_tokens\":%lld,"
            "\"accepted_dspark_mtp\":%lld,\"accepted_dspark_fork_cont\":%lld,"
            "\"accepted_suffix_spine\":%lld,\"accepted_post_fork_suffix_graft\":%lld,"
            "\"accepted_suffix_branch\":%lld,"
            "\"reject_depth_hist\":[%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld],"
            "\"mean_top1_prob_accepted\":%.4f,\"mean_top1_prob_rejected\":%.4f,"
            "\"mean_conf_accepted\":%.4f,\"mean_conf_rejected\":%.4f,"
            "\"avg_propose_ms\":%.3f,\"avg_verify_ms\":%.3f,\"avg_commit_ms\":%.3f,"
            "\"tok_per_s\":%.2f,\"ttft_ms\":%.2f}",
            (long long) verify_rounds, (long long) plain_rounds, (long long) draft_tokens_proposed,
            (long long) draft_tokens_accepted, mean_acc, acc_rate, mean_acc, percentile_streak(0.50),
            percentile_streak(0.90), max_accept_streak, (long long) accept_streak_hist[0],
            (long long) accept_streak_hist[1], (long long) accept_streak_hist[2], (long long) accept_streak_hist[3],
            (long long) accept_streak_hist[4], (long long) accept_streak_hist[5], (long long) accept_streak_hist[6],
            (long long) accept_streak_hist[7], (long long) accept_streak_hist[8], (long long) linear_rounds,
            (long long) tree_rounds, (long long) cond_loop_rounds, mean_lin, mean_tree, mean_nodes, mean_depth,
            mean_bf, max_branching_width, (long long) primary_spine_accepted, (long long) fork_branch_accepted,
            (long long) fork_rescue_rounds, (long long) fork_rescue_bonus_tokens, (long long) accepted_dspark_mtp,
            (long long) accepted_dspark_fork_cont, (long long) accepted_suffix_spine,
            (long long) accepted_post_fork_suffix_graft, (long long) accepted_suffix_branch,
            (long long) reject_depth_hist[0], (long long) reject_depth_hist[1], (long long) reject_depth_hist[2],
            (long long) reject_depth_hist[3], (long long) reject_depth_hist[4], (long long) reject_depth_hist[5],
            (long long) reject_depth_hist[6], (long long) reject_depth_hist[7], (long long) reject_depth_hist[8],
            (long long) reject_depth_hist[9], (long long) reject_depth_hist[10], (long long) reject_depth_hist[11],
            (long long) reject_depth_hist[12], (long long) reject_depth_hist[13], (long long) reject_depth_hist[14],
            (long long) reject_depth_hist[15], p_acc, p_rej, c_acc, c_rej, avg_prop, avg_ver, avg_com, tok_per_s,
            ttft_ms);
        return std::string(buf);
    }
};

}  // namespace strata::ds4
