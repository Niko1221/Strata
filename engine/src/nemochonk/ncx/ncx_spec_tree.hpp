// ncx_spec_tree.hpp - Cleanroom opt-in hybrid linear+tree speculative decoding core and standard telemetry for ncx.
// Pure C++17 (zero CUDA dependencies) so all tree invariants, DFS scheduling, expected-gain knapsack selection,
// lossless greedy/sampled verification, and telemetry counter invariants are directly CPU unit-tested.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace ncx {
namespace spectree {

static constexpr int MAX_T = 8;
static constexpr int MAX_TOP = 4;
static constexpr int MAX_DFS_STACK = 2;  // Proven upper bound for heavy-child-last DFS over all trees with T <= 8
static constexpr int EOS_TOK = 2;

enum class NodeSource : uint8_t {
    ROOT = 0,
    PRED = 1,
    SUFFIX_SPINE = 2,
    DMTP_SPINE = 3,
    DMTP_FORK = 4,
    POST_FORK_SUFFIX = 5,
    DMTP_FORK_CONT = 6,
    SUFFIX_BRANCH = 7,
};

struct SpecTreeConfig {
    int mode = 0;                 // 0 = OFF (stock linear), 1 = auto adaptive (<=8), 2..8 = explicit max tree nodes
    bool adapt = true;            // adaptive linear-vs-tree selection (NCX_DRAFT_TREE_ADAPT=0 forces branching when available)
    bool stats = false;           // emit [SPEC_STATS] JSON telemetry (NCX_SPEC_STATS=1 / STRATA_SPEC_STATS=1 / --spec-stats)
    bool allow_fork_cont = true;  // optional 1-step neural continuation off high-prob depth-0 runner-up (NCX_DRAFT_TREE_FORK_CONT)

    bool enabled() const { return mode > 0; }

    int max_nodes(int engine_max_t) const {
        const int cap = std::max(1, std::min(MAX_T, engine_max_t));
        if (mode <= 0) return cap;
        if (mode == 1) return cap;
        return std::min(cap, mode);
    }

    static SpecTreeConfig parse(int cli_mode = -1, bool cli_stats = false) {
        SpecTreeConfig c;
        if (const char* v = std::getenv("NCX_DRAFT_TREE")) c.mode = std::atoi(v);
        if (cli_mode >= 0) c.mode = cli_mode;
        if (c.mode < 0) c.mode = 0;
        if (c.mode > MAX_T) c.mode = MAX_T;
        if (const char* v = std::getenv("NCX_DRAFT_TREE_ADAPT")) c.adapt = (std::atoi(v) != 0);
        if (const char* v = std::getenv("NCX_DRAFT_TREE_FORK_CONT")) c.allow_fork_cont = (std::atoi(v) != 0);
        const char* s1 = std::getenv("NCX_SPEC_STATS");
        const char* s2 = std::getenv("STRATA_SPEC_STATS");
        c.stats = cli_stats || (s1 && std::atoi(s1) != 0) || (s2 && std::atoi(s2) != 0);
        return c;
    }
};

// GPU-ready POD structs (mirrored in ncx_kernels.hpp / ncx_gdp_prefill.cuh / nc_kernels.cuh)
struct GdpTreeStep {
    uint8_t node;      // tree row index u in [0..T-1]
    int8_t p1;         // parent row in ver_fused, or -1 if pre-tree conv state
    int8_t p2;         // grandparent row in ver_fused, or -1
    int8_t p3;         // great-grandparent row in ver_fused, or -1
    int8_t load_slot;  // -1: continue from current registers; 0..1: load s0/s1 from s_ssm_stack[load_slot] before node
    int8_t save_slot;  // -1: no save; 0..1: save s0/s1 into s_ssm_stack[save_slot] after node
    int8_t pad0;
    int8_t pad1;
};

struct GdpTreeSchedule {
    int32_t T;
    int32_t max_stack;
    GdpTreeStep steps[MAX_T];
};

struct GdpTreePath {
    int32_t n_commit;
    uint8_t idx[MAX_T];
    uint8_t is_linear;
    uint8_t pad[3];
    uint64_t idx_packed;  // byte k = idx[k], zero-stack register shift access on GPU!
};

struct TreeAttnMeta {
    int32_t T;
    uint8_t depth[MAX_T];
    uint8_t anc_mask[MAX_T];
    uint8_t anc_list[MAX_T][MAX_T];
    uint64_t depth_packed;      // byte t = depth[t]
    uint64_t anc_mask_packed;   // byte t = anc_mask[t]
    uint64_t anc_row[MAX_T];    // byte k of anc_row[t] = anc_list[t][k]
};

struct TreePlan8 {
    int T = 1;
    int32_t tok[MAX_T] = {};
    int8_t parent[MAX_T] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint8_t depth[MAX_T] = {};
    uint8_t anc_mask[MAX_T] = {};
    uint8_t anc_list[MAX_T][MAX_T] = {};
    NodeSource source[MAX_T] = {};
    float reach[MAX_T] = {};
    float top1_prob[MAX_T] = {};
    uint8_t is_primary_spine[MAX_T] = {};

    void init_root(int32_t y_cur) {
        T = 1;
        for (int i = 0; i < MAX_T; ++i) {
            tok[i] = 0;
            parent[i] = -1;
            depth[i] = 0;
            anc_mask[i] = 0;
            source[i] = NodeSource::ROOT;
            reach[i] = 0.0f;
            top1_prob[i] = -1.0f;
            is_primary_spine[i] = 0;
            for (int j = 0; j < MAX_T; ++j) anc_list[i][j] = 0;
        }
        tok[0] = y_cur;
        parent[0] = -1;
        depth[0] = 0;
        anc_mask[0] = 1u;
        anc_list[0][0] = 0;
        source[0] = NodeSource::ROOT;
        reach[0] = 1.0f;
        top1_prob[0] = -1.0f;
        is_primary_spine[0] = 1;
    }

    int find_child(int par, int32_t token) const {
        for (int u = par + 1; u < T; ++u) {
            if (parent[u] == par && tok[u] == token) return u;
        }
        return -1;
    }

    int first_child(int par) const {
        for (int u = par + 1; u < T; ++u) {
            if (parent[u] == par) return u;
        }
        return -1;
    }

    int add_node(int8_t par, int32_t token, NodeSource src, float rch, float t1p = -1.0f, bool on_spine = false) {
        if (T >= MAX_T || par < 0 || par >= T) return -1;
        if (find_child(par, token) >= 0) return -1;
        const int u = T++;
        tok[u] = token;
        parent[u] = par;
        depth[u] = (uint8_t)(depth[par] + 1);
        anc_mask[u] = (uint8_t)(anc_mask[par] | (1u << u));
        for (int k = 0; k <= (int)depth[par]; ++k) anc_list[u][k] = anc_list[par][k];
        anc_list[u][depth[u]] = (uint8_t)u;
        source[u] = src;
        reach[u] = rch;
        top1_prob[u] = t1p;
        is_primary_spine[u] = on_spine ? 1 : 0;
        return u;
    }

    bool is_linear() const {
        if (T <= 1) return true;
        for (int u = 1; u < T; ++u) {
            if (parent[u] != u - 1) return false;
        }
        return true;
    }

    bool validate() const {
        if (T < 1 || T > MAX_T) return false;
        if (parent[0] != -1 || depth[0] != 0 || anc_mask[0] != 1u || anc_list[0][0] != 0) return false;
        for (int u = 1; u < T; ++u) {
            const int p = parent[u];
            if (p < 0 || p >= u) return false;
            if (depth[u] != (uint8_t)(depth[p] + 1)) return false;
            if (anc_mask[u] != (uint8_t)(anc_mask[p] | (1u << u))) return false;
            for (int k = 0; k <= (int)depth[p]; ++k) {
                if (anc_list[u][k] != anc_list[p][k]) return false;
            }
            if (anc_list[u][depth[u]] != (uint8_t)u) return false;
            for (int v = p + 1; v < u; ++v) {
                if (parent[v] == p && tok[v] == tok[u]) return false;
            }
        }
        return true;
    }

    int max_depth() const {
        int md = 0;
        for (int u = 0; u < T; ++u) md = std::max(md, (int)depth[u]);
        return md;
    }

    int max_branching_width() const {
        int cnt[MAX_T] = {};
        for (int u = 1; u < T; ++u) ++cnt[depth[u]];
        int mw = 0;
        for (int d = 1; d < MAX_T; ++d) mw = std::max(mw, cnt[d]);
        return mw;
    }

    double mean_branching_factor() const {
        if (T <= 1) return 0.0;
        int deg[MAX_T] = {};
        for (int u = 1; u < T; ++u) ++deg[parent[u]];
        int n_int = 0;
        for (int u = 0; u < T; ++u) if (deg[u] > 0) ++n_int;
        return n_int > 0 ? (double)(T - 1) / (double)n_int : 0.0;
    }
};

inline TreeAttnMeta build_tree_attn_meta(const TreePlan8& plan) {
    TreeAttnMeta m{};
    m.T = plan.T;
    m.depth_packed = 0;
    m.anc_mask_packed = 0;
    for (int u = 0; u < plan.T; ++u) {
        m.depth[u] = plan.depth[u];
        m.anc_mask[u] = plan.anc_mask[u];
        m.depth_packed |= ((uint64_t)plan.depth[u]) << (u * 8);
        m.anc_mask_packed |= ((uint64_t)plan.anc_mask[u]) << (u * 8);
        uint64_t row = 0;
        for (int k = 0; k <= (int)plan.depth[u]; ++k) {
            m.anc_list[u][k] = plan.anc_list[u][k];
            row |= ((uint64_t)plan.anc_list[u][k]) << (k * 8);
        }
        m.anc_row[u] = row;
    }
    return m;
}

// Heavy-child-last DFS bytecode generator for 0-ULP read-only GDP tree verification.
// Guaranteed max_stack <= 2 for every possible rooted tree with T <= 8 nodes.
inline GdpTreeSchedule build_gdp_tree_schedule(const TreePlan8& plan) {
    GdpTreeSchedule sch{};
    sch.T = plan.T;
    sch.max_stack = 0;
    int sub_sz[MAX_T] = {};
    int children[MAX_T][MAX_T] = {};
    int n_ch[MAX_T] = {};
    for (int u = 0; u < plan.T; ++u) sub_sz[u] = 1;
    for (int u = plan.T - 1; u >= 1; --u) {
        const int p = plan.parent[u];
        sub_sz[p] += sub_sz[u];
        children[p][n_ch[p]++] = u;
    }
    // Sort each node's children by ascending subtree size (lightest first, heaviest LAST)
    for (int u = 0; u < plan.T; ++u) {
        for (int i = 0; i < n_ch[u]; ++i) {
            for (int j = i + 1; j < n_ch[u]; ++j) {
                const int a = children[u][i], b = children[u][j];
                if (sub_sz[b] < sub_sz[a] || (sub_sz[b] == sub_sz[a] && b < a)) {
                    children[u][i] = b;
                    children[u][j] = a;
                }
            }
        }
    }

    int out_idx = 0;
    bool slot_used[MAX_DFS_STACK] = {false, false};
    int cur_used = 0;

    auto alloc_slot = [&]() -> int8_t {
        for (int s = 0; s < MAX_DFS_STACK; ++s) {
            if (!slot_used[s]) {
                slot_used[s] = true;
                ++cur_used;
                if (cur_used > sch.max_stack) sch.max_stack = cur_used;
                return (int8_t)s;
            }
        }
        return -1;
    };
    auto free_slot = [&](int8_t s) {
        if (s >= 0 && s < MAX_DFS_STACK && slot_used[s]) {
            slot_used[s] = false;
            --cur_used;
        }
    };

    std::function<void(int, int8_t)> dfs = [&](int u, int8_t load_s) {
        const int8_t p1 = plan.parent[u];
        const int8_t p2 = (p1 >= 0) ? plan.parent[p1] : (int8_t)-1;
        const int8_t p3 = (p2 >= 0) ? plan.parent[p2] : (int8_t)-1;
        int8_t save_s = -1;
        if (n_ch[u] >= 2) save_s = alloc_slot();
        sch.steps[out_idx++] = GdpTreeStep{(uint8_t)u, p1, p2, p3, load_s, save_s, 0, 0};

        if (n_ch[u] == 0) return;
        if (n_ch[u] == 1) {
            dfs(children[u][0], -1);
            return;
        }
        // Visit light children first: child 0 inherits live register state, children 1..k-2 restore from save_s
        dfs(children[u][0], -1);
        for (int i = 1; i + 1 < n_ch[u]; ++i) {
            dfs(children[u][i], save_s);
        }
        // Heavy child (last): reads save_s and frees save_s immediately so its subtree can reuse save_s!
        const int heavy = children[u][n_ch[u] - 1];
        // Note: slot save_s is consumed at the entry step of `heavy` before `heavy` allocates any slot for its own children.
        free_slot(save_s);
        dfs(heavy, save_s);
    };

    dfs(0, -1);
    return sch;
}

// ------------------------------------------------------------------------------------------------
// Hybrid Expected-Gain Knapsack Tree Builder
// ------------------------------------------------------------------------------------------------
struct DmtpSpineInput {
    int len = 0;  // 0..7
    int32_t tok[MAX_T][MAX_TOP] = {};
    float prob[MAX_T][MAX_TOP] = {};      // calibrated draft softmax prob (from k_mtp_proxy_rescore)
    double q_cal[MAX_T][MAX_TOP] = {};    // empirical/calibrated acceptance probability at each (d, r)
    int n_top[MAX_T] = {};                // number of valid candidates at depth d (1..4)
    // Optional 1-step neural continuation off depth-0 runner-up (d=0, r=1)
    int32_t fork0_parent_tok = -1;
    int32_t fork0_cont_tok = -1;
    float fork0_cont_prob = 0.0f;
    double fork0_cont_q = 0.0;
};

struct SuffixBranch {
    std::vector<int32_t> toks;
    int match_len = 0;
    double q = 0.0;
};

struct TreeBuildInput {
    int32_t y_cur = 0;
    int max_t = MAX_T;
    int budget = MAX_T;
    bool sampled = false;
    SpecTreeConfig cfg;
    double plain_rate = 0.0;    // 1 / c1 (tok/ms)
    double margin = 0.03;
    double draft_ms = 0.0;      // already-spent GPU draft time in this cycle (0 for pure pred/look)
    double ema_accept = 0.0;    // EMA of accepted tokens/round (for edit-lock hysteresis)
    // Cost estimators: cost_lin(t) and cost_tree(t) in ms
    std::function<double(int)> cost_lin;
    std::function<double(int)> cost_tree;
    // Optional PRED tokens
    std::vector<int32_t> pred_toks;
    double pred_q = 0.0;
    // Optional multi-branch LOOK continuations from root
    std::vector<SuffixBranch> look_branches;
    // Optional DMTP-5 Top-4 spine
    DmtpSpineInput dmtp;
    // Optional suffix extension callback: propose_after(extra, extra_n, max_k, out_toks, out_match_len) -> count
    std::function<int(const int32_t*, int, int, int32_t*, int&)> propose_after;
    std::function<double(int)> look_q_fn;
};

struct TreeBuildOutput {
    TreePlan8 plan;
    int primary_src = -1;     // 0=pred, 1=look, 2=dmtp, -1=plain
    double expected_toks = 1.0;
    double est_rate = 0.0;
    bool chose_tree = false;
};

inline TreeBuildOutput build_hybrid_spec_tree(const TreeBuildInput& in) {
    TreeBuildOutput out;
    out.plan.init_root(in.y_cur);
    const int eff_max_t = std::max(1, std::min({MAX_T, in.max_t, in.budget}));
    if (eff_max_t <= 1) {
        out.est_rate = in.plain_rate;
        return out;
    }

    struct Cand {
        int parent = -1;
        int32_t tok = 0;
        NodeSource src = NodeSource::ROOT;
        double reach = 0.0;
        float top1_prob = -1.0f;
        bool on_spine = false;
        int depth = 0;
    };
    std::vector<Cand> pool;
    pool.reserve(48);
    pool.push_back(Cand{-1, in.y_cur, NodeSource::ROOT, 1.0, -1.0f, true, 0});

    auto find_pool_child = [&](int par, int32_t token) -> int {
        for (int i = par + 1; i < (int)pool.size(); ++i) {
            if (pool[i].parent == par && pool[i].tok == token) return i;
        }
        return -1;
    };
    auto add_cand = [&](int par, int32_t token, NodeSource src, double rch, float t1p, bool on_spine) -> int {
        if (par < 0 || par >= (int)pool.size() || token < 0) return -1;
        if (pool[par].depth + 1 >= eff_max_t) return -1;
        if (int ex = find_pool_child(par, token); ex >= 0) {
            // Bayesian agreement boost when a confident independent source agrees on the exact same child token
            const double p_old = std::min(0.995, std::max(0.0, pool[ex].reach));
            const double p_new = std::min(0.995, std::max(0.0, rch));
            const double par_r = std::max(1e-6, pool[par].reach);
            const double c_old = std::min(0.99, p_old / par_r);
            const double c_new = std::min(0.99, p_new / par_r);
            if (c_new >= 0.65) {
                const double c_comb = 1.0 - (1.0 - c_old) * (1.0 - c_new);
                pool[ex].reach = std::min(par_r * 0.99, par_r * c_comb);
            } else {
                pool[ex].reach = std::max(pool[ex].reach, p_new);
            }
            if (on_spine) pool[ex].on_spine = true;
            return ex;
        }
        const int idx = (int)pool.size();
        pool.push_back(Cand{par, token, src, rch, t1p, on_spine, pool[par].depth + 1});
        return idx;
    };

    auto path_extra = [&](int idx, int32_t* buf) -> int {
        int rev[MAX_T];
        int len = 0;
        int cur = idx;
        while (cur > 0 && len < MAX_T) {
            rev[len++] = pool[cur].tok;
            cur = pool[cur].parent;
        }
        for (int i = 0; i < len; ++i) buf[i] = rev[len - 1 - i];
        return len;
    };

    auto graft_suffix = [&](int node_idx, NodeSource src, int min_match, int max_ext) {
        if (!in.propose_after || !in.look_q_fn || node_idx <= 0 || max_ext <= 0) return;
        if (pool[node_idx].tok == EOS_TOK) return;
        int32_t extra[MAX_T];
        const int ex_n = path_extra(node_idx, extra);
        if (ex_n <= 0) return;
        int32_t ext[MAX_T];
        int mlen = 0;
        const int room = std::min(max_ext, eff_max_t - 1 - pool[node_idx].depth);
        if (room <= 0) return;
        const int got = in.propose_after(extra, ex_n, room, ext, mlen);
        if (got <= 0 || mlen < min_match) return;
        const double q_ext = in.look_q_fn(mlen);
        int cur = node_idx;
        double rch = pool[node_idx].reach;
        for (int j = 0; j < got; ++j) {
            rch *= q_ext;
            cur = add_cand(cur, ext[j], src, rch, -1.0f, pool[node_idx].on_spine && src == NodeSource::SUFFIX_SPINE);
            if (cur < 0 || ext[j] == EOS_TOK) break;
        }
    };

    // Determine primary candidate source
    const bool have_pred = !in.pred_toks.empty() && in.pred_q > 0.0;
    const bool have_dmtp = in.dmtp.len > 0;
    const bool have_look = !in.look_branches.empty();

    bool locked_copy_linear = false;
    if (have_pred) {
        out.primary_src = 0;
        int cur = 0;
        double rch = 1.0;
        for (int j = 0; j < (int)in.pred_toks.size() && j < eff_max_t - 1; ++j) {
            rch *= in.pred_q;
            cur = add_cand(cur, in.pred_toks[(size_t)j], NodeSource::PRED, rch, -1.0f, true);
            if (cur < 0 || in.pred_toks[(size_t)j] == EOS_TOK) break;
        }
        locked_copy_linear = (in.pred_toks.size() >= 4 && in.pred_q >= 0.80);
    }

    if (have_dmtp && !have_pred) {
        out.primary_src = 2;
        int spine_idx[MAX_T];
        spine_idx[0] = 0;
        int sp_len = 0;
        double rch = 1.0;
        for (int d = 0; d < in.dmtp.len && d < eff_max_t - 1; ++d) {
            if (in.dmtp.n_top[d] <= 0) break;
            const int32_t t0 = in.dmtp.tok[d][0];
            const double q0 = std::max(0.0, std::min(0.995, in.dmtp.q_cal[d][0]));
            const float p0 = in.dmtp.prob[d][0];
            rch *= q0;
            const int u = add_cand(spine_idx[d], t0, NodeSource::DMTP_SPINE, rch, p0, true);
            if (u < 0) break;
            spine_idx[d + 1] = u;
            sp_len = d + 1;
            if (t0 == EOS_TOK) break;
        }
        // Free suffix tail extension off primary spine end (matching stock linear's proven joint/match-len gate)
        if (sp_len >= 2 && sp_len < eff_max_t - 1 && pool[spine_idx[sp_len]].reach >= 0.45) {
            graft_suffix(spine_idx[sp_len], NodeSource::SUFFIX_SPINE, 5, eff_max_t - 1 - sp_len);
        }

        // Sparse runner-up forks from DMTP-5 Top-4 at every spine depth (ZERO extra GPU draft cost!)
        const double min_fork_reach = 0.055;
        const bool edit_lock = in.cfg.adapt && (in.ema_accept >= 4.5) && (in.dmtp.prob[0][0] >= 0.88f);
        for (int d = 0; d < sp_len; ++d) {
            const int par = spine_idx[d];
            if (pool[par].tok == EOS_TOK && d > 0) break;
            const double par_r = pool[par].reach;
            const int nt = std::min(MAX_TOP, in.dmtp.n_top[d]);
            for (int r = 1; r < nt; ++r) {
                const int32_t ft = in.dmtp.tok[d][r];
                if (ft < 0) continue;
                const double qf = std::max(0.0, std::min(0.98, in.dmtp.q_cal[d][r]));
                const double fr = par_r * qf;
                if (fr < min_fork_reach) continue;
                if (edit_lock && fr < 0.14) continue;
                const int f_idx = add_cand(par, ft, NodeSource::DMTP_FORK, fr, in.dmtp.prob[d][r], false);
                if (f_idx < 0) continue;
                // Post-fork suffix-echo chain grafting off forked branch node (ZERO GPU cost!)
                graft_suffix(f_idx, NodeSource::POST_FORK_SUFFIX, (d == 0 ? 3 : 4), 3);
                // Optional 1-step neural continuation off depth-0 runner-up
                if (d == 0 && r == 1 && in.dmtp.fork0_parent_tok == ft && in.dmtp.fork0_cont_tok >= 0 && ft != EOS_TOK) {
                    const double cr = fr * std::max(0.0, std::min(0.99, in.dmtp.fork0_cont_q));
                    if (cr >= min_fork_reach) {
                        const int c_idx = add_cand(f_idx, in.dmtp.fork0_cont_tok, NodeSource::DMTP_FORK_CONT, cr, in.dmtp.fork0_cont_prob, false);
                        if (c_idx >= 0) graft_suffix(c_idx, NodeSource::POST_FORK_SUFFIX, 4, 2);
                    }
                }
            }
        }
    }

    // Add root suffix-echo branches (primary source for Ultra / LOOK-only, or competing branch alongside DMTP)
    if (have_look && !have_pred) {
        if (!have_dmtp) out.primary_src = 1;
        for (size_t bi = 0; bi < in.look_branches.size() && bi < 4; ++bi) {
            const auto& br = in.look_branches[bi];
            if (br.toks.empty() || br.q <= 0.0) continue;
            const bool is_main_look = (!have_dmtp && bi == 0);
            const NodeSource src = is_main_look ? NodeSource::SUFFIX_SPINE : NodeSource::SUFFIX_BRANCH;
            // Weight secondary look branches conservatively when multiple historical matches compete
            const double branch_scale = (bi == 0) ? 1.0 : (bi == 1 ? 0.55 : (bi == 2 ? 0.35 : 0.25));
            int cur = 0;
            double rch = branch_scale;
            for (int j = 0; j < (int)br.toks.size() && j < eff_max_t - 1; ++j) {
                rch *= br.q;
                cur = add_cand(cur, br.toks[(size_t)j], src, rch, -1.0f, is_main_look);
                if (cur < 0 || br.toks[(size_t)j] == EOS_TOK) break;
            }
        }
        if (!have_dmtp && in.look_branches.size() == 1 && in.look_branches[0].match_len >= 6 && in.look_branches[0].toks.size() >= 4) {
            locked_copy_linear = true;
        }
    }

    // 1. Evaluate best PURE LINEAR spine across every candidate root branch (DMTP spine or LOOK branch)
    // Use persistent plain-step cost c1 = 1 / plain_rate (never expires after 96 ticks like S.cost(1)!)
    const double c1_plain = (in.plain_rate > 0.0) ? (1.0 / in.plain_rate) : in.cost_lin(1);
    const double plain_with_dt = (in.draft_ms > 0.0) ? (1.0 / (c1_plain + in.draft_ms)) : in.plain_rate;
    TreePlan8 best_lin;
    best_lin.init_root(in.y_cur);
    double best_lin_E = 1.0;
    double best_lin_rate = plain_with_dt;
    auto eval_linear_from = [&](int first_child, double chain_draft_ms) {
        std::vector<int> chain_idx;
        int cur = first_child;
        chain_idx.push_back(cur);
        while ((int)chain_idx.size() < eff_max_t - 1) {
            int best_c = -1;
            double best_r = -1.0;
            const bool want_spine = pool[first_child].on_spine;
            for (int i = cur + 1; i < (int)pool.size(); ++i) {
                if (pool[i].parent != cur) continue;
                const bool i_spine = want_spine && pool[i].on_spine;
                if (i_spine && (best_c < 0 || !pool[best_c].on_spine || pool[i].reach > best_r)) {
                    best_c = i;
                    best_r = pool[i].reach;
                } else if (best_c < 0 || ((!want_spine || !pool[best_c].on_spine) && pool[i].reach > best_r)) {
                    best_c = i;
                    best_r = pool[i].reach;
                }
            }
            if (best_c < 0) break;
            chain_idx.push_back(best_c);
            cur = best_c;
        }
        double E = 1.0;
        int best_k = 0;
        double local_best_r = best_lin_rate;
        double local_best_E = 1.0;
        for (int k = 1; k <= (int)chain_idx.size(); ++k) {
            E += pool[chain_idx[(size_t)(k - 1)]].reach;
            const double r = E / (in.cost_lin(k + 1) + chain_draft_ms);
            if (r > local_best_r) {
                local_best_r = r;
                local_best_E = E;
                best_k = k;
            }
        }
        if (best_k > 0) {
            best_lin.init_root(in.y_cur);
            for (int k = 0; k < best_k; ++k) {
                const Cand& c = pool[chain_idx[(size_t)k]];
                best_lin.add_node((int8_t)k, c.tok, c.src, (float)c.reach, c.top1_prob, true);
            }
            best_lin_rate = local_best_r;
            best_lin_E = local_best_E;
        }
    };
    for (int i = 1; i < (int)pool.size(); ++i) {
        if (pool[i].parent != 0) continue;
        // Include sunk current-cycle draft_ms uniformly across all root candidates so every branch
        // optimizes the exact same current-cycle throughput E / (verify_ms + draft_ms).
        eval_linear_from(i, in.draft_ms);
    }

    // 2. Evaluate best HYBRID TREE via prefix-closed maximum-reach knapsack
    TreePlan8 best_tree;
    best_tree.init_root(in.y_cur);
    double best_tree_E = 1.0;
    double best_tree_rate = plain_with_dt;
    bool best_tree_nonlin = false;

    if (in.cfg.enabled() && pool.size() > 1) {
        std::vector<int> pool_to_plan(pool.size(), -1);
        std::vector<uint8_t> selected(pool.size(), 0);
        pool_to_plan[0] = 0;
        selected[0] = 1;

        TreePlan8 cur_plan;
        cur_plan.init_root(in.y_cur);
        double cur_E = 1.0;

        for (int step = 1; step < eff_max_t; ++step) {
            int best_i = -1;
            double best_r = -1.0;
            for (int i = 1; i < (int)pool.size(); ++i) {
                if (selected[i] || !selected[pool[i].parent]) continue;
                if (pool[i].reach > best_r) {
                    best_r = pool[i].reach;
                    best_i = i;
                }
            }
            if (best_i < 0 || best_r <= 0.0) break;
            selected[best_i] = 1;
            const int par_plan = pool_to_plan[pool[best_i].parent];
            const int u = cur_plan.add_node((int8_t)par_plan, pool[best_i].tok, pool[best_i].src,
                                            (float)pool[best_i].reach, pool[best_i].top1_prob, pool[best_i].on_spine);
            if (u < 0) break;
            pool_to_plan[best_i] = u;
            cur_E += pool[best_i].reach;
            const double c_ms = cur_plan.is_linear() ? in.cost_lin(cur_plan.T) : in.cost_tree(cur_plan.T);
            const double r = cur_E / (c_ms + in.draft_ms);
            if (r > best_tree_rate || (!in.cfg.adapt && !cur_plan.is_linear() && cur_plan.T <= eff_max_t && r >= best_tree_rate * 0.92)) {
                best_tree_rate = r;
                best_tree_E = cur_E;
                best_tree = cur_plan;
                best_tree_nonlin = !cur_plan.is_linear();
            }
        }
    }

    // 3. Adaptive arbitration: pick hybrid tree vs linear vs plain
    const double plain_thresh = (in.draft_ms > 0.0)
        ? plain_with_dt
        : (in.plain_rate * (1.0 + in.margin));
    const bool same_t_or_smaller = (best_tree.T <= best_lin.T);
    const double hyst = locked_copy_linear ? 0.035
                      : (in.ema_accept >= 4.5 ? 0.025
                      : (same_t_or_smaller ? 0.005 : 0.025));

    const bool tree_wins = in.cfg.enabled() && best_tree.T > 1 && best_tree_nonlin &&
                           (!in.cfg.adapt || (best_tree_rate > best_lin_rate * (1.0 + hyst) && best_tree_rate > plain_thresh));
    const bool lin_wins = (best_lin.T > 1 && best_lin_rate > plain_thresh);

    if (tree_wins) {
        out.plan = best_tree;
        out.expected_toks = best_tree_E;
        out.est_rate = best_tree_rate;
        out.chose_tree = true;
    } else if (lin_wins) {
        out.plan = best_lin;
        out.expected_toks = best_lin_E;
        out.est_rate = best_lin_rate;
        out.chose_tree = false;
    } else if (in.cfg.enabled() && best_tree.T > 1 && !best_tree_nonlin && best_tree_rate > plain_thresh) {
        out.plan = best_tree;
        out.expected_toks = best_tree_E;
        out.est_rate = best_tree_rate;
        out.chose_tree = false;
    } else {
        out.plan.init_root(in.y_cur);
        out.primary_src = -1;
        out.expected_toks = 1.0;
        out.est_rate = in.plain_rate;
        out.chose_tree = false;
    }
    if (out.plan.T > 1) {
        const NodeSource s1 = out.plan.source[1];
        if (s1 == NodeSource::PRED) out.primary_src = 0;
        else if (s1 == NodeSource::SUFFIX_SPINE || s1 == NodeSource::SUFFIX_BRANCH) out.primary_src = 1;
        else out.primary_src = 2;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------
// Lossless Tree Verification Walkers (Greedy, Direct Sampled, and Leviathan Multi-Child Residual)
// ------------------------------------------------------------------------------------------------
struct TreeWalkResult {
    int n_accepted = 0;
    int bonus_tok = -1;
    GdpTreePath commit_path{};
    int32_t emitted[MAX_T] = {};
    int n_emitted = 0;
    bool hit_eos = false;
    bool fork_rescued = false;
    int primary_spine_acc = 0;
    int fork_branch_acc = 0;
    int acc_dmtp = 0;
    int acc_suffix_spine = 0;
    int acc_post_fork_suffix = 0;
    int acc_pred = 0;
    int reject_depth = -1;
    int n_top1_acc = 0;
    int n_top1_rej = 0;
    double sum_top1_acc = 0.0;
    double sum_top1_rej = 0.0;
};

inline void record_accepted_attribution(const TreePlan8& plan, int child, bool on_rescued_branch, TreeWalkResult& res) {
    if (on_rescued_branch || !plan.is_primary_spine[child]) {
        ++res.fork_branch_acc;
    } else {
        ++res.primary_spine_acc;
    }
    switch (plan.source[child]) {
        case NodeSource::PRED:             ++res.acc_pred; break;
        case NodeSource::SUFFIX_SPINE:     ++res.acc_suffix_spine; break;
        case NodeSource::POST_FORK_SUFFIX: ++res.acc_post_fork_suffix; break;
        case NodeSource::SUFFIX_BRANCH:
            if (on_rescued_branch) ++res.acc_post_fork_suffix;
            else ++res.acc_suffix_spine;
            break;
        case NodeSource::DMTP_SPINE:
        case NodeSource::DMTP_FORK:
        case NodeSource::DMTP_FORK_CONT:
            ++res.acc_dmtp;
            break;
        default: break;
    }
}

// Unified walker: `pick_row(u)` returns the target token (argmax for greedy, or exact sample y_u ~ p_u for sampled)
// strictly for visited nodes along the accepted path (identical RNG consumption to plain T=1!).
template <class PickRowFn>
inline TreeWalkResult walk_spec_tree(const TreePlan8& plan, int budget, PickRowFn&& pick_row) {
    TreeWalkResult res{};
    res.commit_path.n_commit = 0;
    res.commit_path.is_linear = 1;
    if (budget <= 0 || plan.T <= 0) return res;

    int cur = 0;
    bool on_rescued_branch = false;
    res.commit_path.idx[res.commit_path.n_commit++] = 0;
    res.commit_path.idx_packed = 0;

    while (true) {
        const int32_t target_tok = pick_row(cur);
        // Find primary spine child of `cur` (if any) for fork-rescue and calibration telemetry
        int spine_child = -1;
        for (int v = cur + 1; v < plan.T; ++v) {
            if (plan.parent[v] == cur && plan.is_primary_spine[v]) { spine_child = v; break; }
        }
        const int matched = plan.find_child(cur, target_tok);
        const bool can_accept = (matched > 0) && (target_tok != EOS_TOK) && (res.n_emitted + 1 < budget);

        if (spine_child > 0 && plan.top1_prob[spine_child] >= 0.0f) {
            if (matched == spine_child) {
                ++res.n_top1_acc;
                res.sum_top1_acc += (double)plan.top1_prob[spine_child];
            } else {
                ++res.n_top1_rej;
                res.sum_top1_rej += (double)plan.top1_prob[spine_child];
            }
        }

        if (can_accept) {
            if (!on_rescued_branch && spine_child > 0 && matched != spine_child) {
                on_rescued_branch = true;
                res.fork_rescued = true;
            }
            ++res.n_accepted;
            res.emitted[res.n_emitted++] = target_tok;
            const int ci = res.commit_path.n_commit++;
            res.commit_path.idx[ci] = (uint8_t)matched;
            res.commit_path.idx_packed |= ((uint64_t)(uint8_t)matched) << (ci * 8);
            if (matched != ci) res.commit_path.is_linear = 0;
            record_accepted_attribution(plan, matched, on_rescued_branch, res);
            cur = matched;
            continue;
        }

        // Stop here: emit target_tok as the exact bonus token (do not feed EOS into commit_path!)
        if (plan.first_child(cur) > 0 && matched < 0) {
            res.reject_depth = (int)plan.depth[cur];
        }
        res.bonus_tok = target_tok;
        if (res.n_emitted < budget) {
            res.emitted[res.n_emitted++] = target_tok;
            if (target_tok == EOS_TOK) res.hit_eos = true;
        }
        break;
    }
    return res;
}

// Pure-CPU Leviathan one-hot primary + exact residual multi-child rejection sampling verifier
// (proves equivalence with direct target sample match in 400K-trial chi-squared CPU tests).
inline int32_t sample_leviathan_tree_node(const double* p_target, int V, int32_t primary_child_tok, std::mt19937_64& rng) {
    if (primary_child_tok >= 0 && primary_child_tok < V) {
        const double p_c0 = p_target[primary_child_tok];
        if (p_c0 >= 1.0) return primary_child_tok;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        if (p_c0 > 0.0 && u01(rng) < p_c0) return primary_child_tok;
        // Residual distribution: p_res(x) = p(x) / (1 - p(c0)) for x != c0
        const double rest = 1.0 - p_c0;
        if (rest <= 0.0) return primary_child_tok;
        const double r = u01(rng) * rest;
        double acc = 0.0;
        int last = primary_child_tok;
        for (int x = 0; x < V; ++x) {
            if (x == primary_child_tok) continue;
            acc += p_target[x];
            last = x;
            if (r <= acc) return x;
        }
        return last;
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(rng);
    double acc = 0.0;
    for (int x = 0; x < V; ++x) {
        acc += p_target[x];
        if (r <= acc) return x;
    }
    return V - 1;
}

// ------------------------------------------------------------------------------------------------
// Standard speculative decoding telemetry contract.
// Zero hot-path overhead when stats == false.
// ------------------------------------------------------------------------------------------------
struct SpecTreeTelemetry {
    uint64_t verify_rounds = 0;        // rounds with >= 1 draft proposed
    uint64_t plain_rounds = 0;         // rounds with T == 1 (no drafts)
    uint64_t draft_tokens_proposed = 0;
    uint64_t draft_tokens_accepted = 0;
    uint64_t total_emitted = 0;

    uint64_t linear_rounds = 0;
    uint64_t tree_rounds = 0;
    uint64_t cond_loop_rounds = 0;
    uint64_t linear_accepted = 0;
    uint64_t tree_accepted = 0;

    uint64_t tree_nodes_sum = 0;
    uint64_t tree_depth_sum = 0;
    double tree_branch_factor_sum = 0.0;
    int max_branching_width = 0;

    uint64_t primary_spine_accepted = 0;
    uint64_t fork_branch_accepted = 0;
    uint64_t fork_rescue_rounds = 0;
    uint64_t fork_rescue_bonus_tokens = 0;

    uint64_t accepted_dmtp = 0;
    uint64_t accepted_suffix_spine = 0;
    uint64_t accepted_post_fork_suffix_graft = 0;
    uint64_t accepted_pred = 0;

    uint64_t reject_depth_hist[MAX_T] = {};
    uint64_t streak_exact[65] = {};    // exact counts for streak 0..63, slot 64 = 64+
    int max_accept_streak = 0;

    uint64_t n_top1_acc = 0;
    uint64_t n_top1_rej = 0;
    double sum_top1_acc = 0.0;
    double sum_top1_rej = 0.0;

    double total_propose_ms = 0.0;
    double total_verify_ms = 0.0;
    double total_commit_ms = 0.0;

    void reset() { *this = SpecTreeTelemetry{}; }

    void record_linear_round(int K, int n_acc, int n_emitted, int src, int mtp_len,
                             double propose_ms, double verify_ms, double commit_ms = 0.0) {
        total_propose_ms += propose_ms;
        total_verify_ms += verify_ms;
        total_commit_ms += commit_ms;
        total_emitted += (uint64_t)std::max(0, n_emitted);
        if (K <= 0) {
            ++plain_rounds;
            return;
        }
        ++verify_rounds;
        ++linear_rounds;
        draft_tokens_proposed += (uint64_t)K;
        const int acc = std::max(0, n_acc);
        draft_tokens_accepted += (uint64_t)acc;
        linear_accepted += (uint64_t)acc;
        primary_spine_accepted += (uint64_t)acc;
        if (acc > max_accept_streak) max_accept_streak = acc;
        ++streak_exact[acc < 64 ? acc : 64];
        if (src == 0) accepted_pred += (uint64_t)acc;
        else if (src == 1) accepted_suffix_spine += (uint64_t)acc;
        else {
            const int dm = std::min(acc, std::max(0, mtp_len));
            accepted_dmtp += (uint64_t)dm;
            accepted_suffix_spine += (uint64_t)(acc - dm);
        }
        if (acc < K) {
            const int rd = std::min(acc, MAX_T - 1);
            ++reject_depth_hist[rd];
        }
    }

    void record_round(const TreePlan8& plan, const TreeWalkResult& res, double propose_ms, double verify_ms, double commit_ms) {
        total_propose_ms += propose_ms;
        total_verify_ms += verify_ms;
        total_commit_ms += commit_ms;
        total_emitted += (uint64_t)res.n_emitted;

        if (plan.T <= 1) {
            ++plain_rounds;
            return;
        }
        ++verify_rounds;
        draft_tokens_proposed += (uint64_t)(plan.T - 1);
        draft_tokens_accepted += (uint64_t)res.n_accepted;

        const int st = std::max(0, res.n_accepted);
        if (st > max_accept_streak) max_accept_streak = st;
        ++streak_exact[st < 64 ? st : 64];

        if (plan.is_linear()) {
            ++linear_rounds;
            linear_accepted += (uint64_t)res.n_accepted;
        } else {
            ++tree_rounds;
            tree_accepted += (uint64_t)res.n_accepted;
            tree_nodes_sum += (uint64_t)plan.T;
            tree_depth_sum += (uint64_t)plan.max_depth();
            tree_branch_factor_sum += plan.mean_branching_factor();
            max_branching_width = std::max(max_branching_width, plan.max_branching_width());
        }

        primary_spine_accepted += (uint64_t)res.primary_spine_acc;
        fork_branch_accepted += (uint64_t)res.fork_branch_acc;
        if (res.fork_rescued) {
            ++fork_rescue_rounds;
            fork_rescue_bonus_tokens += (uint64_t)res.fork_branch_acc;
        }

        accepted_dmtp += (uint64_t)res.acc_dmtp;
        accepted_suffix_spine += (uint64_t)res.acc_suffix_spine;
        accepted_post_fork_suffix_graft += (uint64_t)res.acc_post_fork_suffix;
        accepted_pred += (uint64_t)res.acc_pred;

        if (res.reject_depth >= 0 && res.reject_depth < MAX_T) {
            ++reject_depth_hist[res.reject_depth];
        }

        n_top1_acc += (uint64_t)res.n_top1_acc;
        n_top1_rej += (uint64_t)res.n_top1_rej;
        sum_top1_acc += res.sum_top1_acc;
        sum_top1_rej += res.sum_top1_rej;
    }

    int streak_percentile(double q) const {
        if (verify_rounds == 0) return 0;
        const uint64_t target = (uint64_t)std::ceil(q * (double)verify_rounds);
        uint64_t cum = 0;
        for (int s = 0; s <= 64; ++s) {
            cum += streak_exact[s];
            if (cum >= target) return s;
        }
        return max_accept_streak;
    }

    // Standard 9-bucket histogram: 0, 1, 2, 3, 4-5, 6-8, 9-12, 13-15, 16+
    void streak_histogram_9(uint64_t out[9]) const {
        for (int i = 0; i < 9; ++i) out[i] = 0;
        out[0] = streak_exact[0];
        out[1] = streak_exact[1];
        out[2] = streak_exact[2];
        out[3] = streak_exact[3];
        out[4] = streak_exact[4] + streak_exact[5];
        out[5] = streak_exact[6] + streak_exact[7] + streak_exact[8];
        for (int s = 9; s <= 12; ++s) out[6] += streak_exact[s];
        for (int s = 13; s <= 15; ++s) out[7] += streak_exact[s];
        for (int s = 16; s <= 64; ++s) out[8] += streak_exact[s];
    }

    bool check_invariants() const {
        if (linear_rounds + tree_rounds != verify_rounds) return false;
        if (primary_spine_accepted + fork_branch_accepted != draft_tokens_accepted) return false;
        if (accepted_dmtp + accepted_suffix_spine + accepted_post_fork_suffix_graft + accepted_pred != draft_tokens_accepted) return false;
        if (linear_accepted + tree_accepted != draft_tokens_accepted) return false;
        uint64_t h9[9];
        streak_histogram_9(h9);
        uint64_t hsum = 0;
        for (int i = 0; i < 9; ++i) hsum += h9[i];
        if (hsum != verify_rounds) return false;
        return true;
    }

    std::string to_json(double tok_per_s, double ttft_ms, int draft_tree_mode, bool sampled) const {
        const uint64_t tot_rounds = verify_rounds + plain_rounds;
        const double mean_acc = verify_rounds ? (double)draft_tokens_accepted / (double)verify_rounds : 0.0;
        const double mean_emit = tot_rounds ? (double)total_emitted / (double)tot_rounds : 0.0;
        const double acc_rate = draft_tokens_proposed ? (double)draft_tokens_accepted / (double)draft_tokens_proposed : 0.0;
        const double mean_lin = linear_rounds ? (double)linear_accepted / (double)linear_rounds : 0.0;
        const double mean_tree = tree_rounds ? (double)tree_accepted / (double)tree_rounds : 0.0;
        const double mean_nodes = tree_rounds ? (double)tree_nodes_sum / (double)tree_rounds : 0.0;
        const double mean_depth = tree_rounds ? (double)tree_depth_sum / (double)tree_rounds : 0.0;
        const double mean_bf = tree_rounds ? tree_branch_factor_sum / (double)tree_rounds : 0.0;
        const double p_acc = n_top1_acc ? sum_top1_acc / (double)n_top1_acc : 0.0;
        const double p_rej = n_top1_rej ? sum_top1_rej / (double)n_top1_rej : 0.0;
        const double avg_prop = tot_rounds ? total_propose_ms / (double)tot_rounds : 0.0;
        const double avg_ver = tot_rounds ? total_verify_ms / (double)tot_rounds : 0.0;
        const double avg_com = tot_rounds ? total_commit_ms / (double)tot_rounds : 0.0;

        uint64_t h9[9];
        streak_histogram_9(h9);
        char buf[2048];
        std::snprintf(
            buf, sizeof(buf),
            "{\"engine\":\"ncx\",\"draft_tree\":%d,\"sampled\":%s,"
            "\"verify_rounds\":%llu,\"plain_rounds\":%llu,"
            "\"draft_tokens_proposed\":%llu,\"draft_tokens_accepted\":%llu,"
            "\"mean_accepted_per_round\":%.4f,\"mean_emitted_per_round\":%.4f,\"acceptance_rate\":%.4f,"
            "\"mean_accept_streak\":%.4f,\"p50_accept_streak\":%d,\"p90_accept_streak\":%d,\"max_accept_streak\":%d,"
            "\"accept_streak_hist\":{\"0\":%llu,\"1\":%llu,\"2\":%llu,\"3\":%llu,\"4-5\":%llu,\"6-8\":%llu,\"9-12\":%llu,\"13-15\":%llu,\"16+\":%llu},"
            "\"linear_rounds\":%llu,\"tree_rounds\":%llu,\"cond_loop_rounds\":%llu,"
            "\"mean_accepted_linear_round\":%.4f,\"mean_accepted_tree_round\":%.4f,"
            "\"mean_tree_nodes\":%.3f,\"mean_tree_depth\":%.3f,\"mean_branching_factor\":%.3f,\"max_branching_width\":%d,"
            "\"primary_spine_accepted\":%llu,\"fork_branch_accepted\":%llu,"
            "\"fork_rescue_rounds\":%llu,\"fork_rescue_bonus_tokens\":%llu,"
            "\"accepted_dmtp\":%llu,\"accepted_suffix_spine\":%llu,\"accepted_post_fork_suffix_graft\":%llu,\"accepted_pred\":%llu,"
            "\"reject_depth_hist\":[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu],"
            "\"mean_top1_prob_accepted\":%.4f,\"mean_top1_prob_rejected\":%.4f,"
            "\"avg_propose_ms\":%.3f,\"avg_verify_ms\":%.3f,\"avg_commit_ms\":%.3f,"
            "\"tok_per_s\":%.2f,\"ttft_ms\":%.2f}",
            draft_tree_mode, sampled ? "true" : "false",
            (unsigned long long)verify_rounds, (unsigned long long)plain_rounds,
            (unsigned long long)draft_tokens_proposed, (unsigned long long)draft_tokens_accepted,
            mean_acc, mean_emit, acc_rate,
            mean_acc, streak_percentile(0.50), streak_percentile(0.90), max_accept_streak,
            (unsigned long long)h9[0], (unsigned long long)h9[1], (unsigned long long)h9[2], (unsigned long long)h9[3],
            (unsigned long long)h9[4], (unsigned long long)h9[5], (unsigned long long)h9[6], (unsigned long long)h9[7], (unsigned long long)h9[8],
            (unsigned long long)linear_rounds, (unsigned long long)tree_rounds, (unsigned long long)cond_loop_rounds,
            mean_lin, mean_tree,
            mean_nodes, mean_depth, mean_bf, max_branching_width,
            (unsigned long long)primary_spine_accepted, (unsigned long long)fork_branch_accepted,
            (unsigned long long)fork_rescue_rounds, (unsigned long long)fork_rescue_bonus_tokens,
            (unsigned long long)accepted_dmtp, (unsigned long long)accepted_suffix_spine,
            (unsigned long long)accepted_post_fork_suffix_graft, (unsigned long long)accepted_pred,
            (unsigned long long)reject_depth_hist[0], (unsigned long long)reject_depth_hist[1],
            (unsigned long long)reject_depth_hist[2], (unsigned long long)reject_depth_hist[3],
            (unsigned long long)reject_depth_hist[4], (unsigned long long)reject_depth_hist[5],
            (unsigned long long)reject_depth_hist[6], (unsigned long long)reject_depth_hist[7],
            p_acc, p_rej,
            avg_prop, avg_ver, avg_com,
            tok_per_s, ttft_ms);
        return std::string(buf);
    }
};

}  // namespace spectree
}  // namespace ncx
