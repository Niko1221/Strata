// =============================================================================
// engine/src/nemochonk/nemochonk_suffix_drafter.cpp
//
// Zero-VRAM Online Suffix-Automaton (`SAM`) Speculative `LiteTree` Drafter.
// =============================================================================

#include "strata/nemochonk/nemochonk_suffix_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace strata::nemochonk {

SuffixAutomatonDrafter::SuffixAutomatonDrafter(const SamConfig& cfg) : cfg_(cfg) {
    if (cfg_.max_tokens < 4u) cfg_.max_tokens = 4u;
    if (cfg_.min_match_len < 1u) cfg_.min_match_len = 1u;
    if (cfg_.max_draft_len < 1u) cfg_.max_draft_len = 1u;
    if (cfg_.max_tail_len < 1u) cfg_.max_tail_len = 1u;
    init_root();
}

void SuffixAutomatonDrafter::init_root() noexcept {
    states_.clear();
    states_.reserve(1024u);
    states_.emplace_back();
    states_[0].link         = -1;
    states_[0].len          = 0;
    states_[0].last_end_pos = -1;
    states_[0].prev_end_pos = -1;
    states_[0].hit_count    = 0u;
    last_                   = 0;
    num_transitions_        = 0u;
}

void SuffixAutomatonDrafter::clear() noexcept {
    tape_.clear();
    init_root();
    total_tokens_extended_ = 0u;
    window_rebuilds_       = 0u;
    queries_               = 0u;
    query_hits_            = 0u;
}

void SuffixAutomatonDrafter::configure(const SamConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.max_tokens < 4u) cfg_.max_tokens = 4u;
    if (cfg_.min_match_len < 1u) cfg_.min_match_len = 1u;
    if (cfg_.max_draft_len < 1u) cfg_.max_draft_len = 1u;
    if (cfg_.max_tail_len < 1u) cfg_.max_tail_len = 1u;
    if (tape_.size() > cfg_.max_tokens) {
        rebuild_sliding_window();
    }
}

int32_t SuffixAutomatonDrafter::get_trans(int32_t state, int32_t tok) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    const SamState& st = states_[static_cast<size_t>(state)];
    for (uint8_t i = 0u; i < st.inline_deg; ++i) {
        if (st.inline_edges[i].tok == tok) {
            return st.inline_edges[i].target;
        }
    }
    if (st.overflow) {
        const auto it = st.overflow->find(tok);
        if (it != st.overflow->end()) return it->second;
    }
    return -1;
}

void SuffixAutomatonDrafter::set_trans(int32_t state, int32_t tok, int32_t target) {
    SamState& st = states_[static_cast<size_t>(state)];
    for (uint8_t i = 0u; i < st.inline_deg; ++i) {
        if (st.inline_edges[i].tok == tok) {
            st.inline_edges[i].target = target;
            return;
        }
    }
    if (st.overflow) {
        auto it = st.overflow->find(tok);
        if (it != st.overflow->end()) {
            it->second = target;
            return;
        }
        (*st.overflow)[tok] = target;
        ++num_transitions_;
        return;
    }
    if (st.inline_deg < kInlineEdgeCap) {
        st.inline_edges[st.inline_deg++] = Edge{tok, target};
        ++num_transitions_;
        return;
    }
    st.overflow = std::make_unique<std::unordered_map<int32_t, int32_t>>();
    (*st.overflow)[tok] = target;
    ++num_transitions_;
}

void SuffixAutomatonDrafter::collect_outgoing(int32_t state, std::vector<Edge>& out) const {
    out.clear();
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return;
    const SamState& st = states_[static_cast<size_t>(state)];
    for (uint8_t i = 0u; i < st.inline_deg; ++i) {
        out.push_back(st.inline_edges[i]);
    }
    if (st.overflow) {
        for (const auto& kv : *st.overflow) {
            out.push_back(Edge{kv.first, kv.second});
        }
    }
}

void SuffixAutomatonDrafter::extend_raw(int32_t tok) {
    const int32_t pos = static_cast<int32_t>(tape_.size());
    tape_.push_back(tok);

    const int32_t cur = static_cast<int32_t>(states_.size());
    states_.emplace_back();
    states_[static_cast<size_t>(cur)].len          = states_[static_cast<size_t>(last_)].len + 1;
    states_[static_cast<size_t>(cur)].last_end_pos = pos;
    states_[static_cast<size_t>(cur)].prev_end_pos = -1;
    states_[static_cast<size_t>(cur)].hit_count    = 1u;

    int32_t p = last_;
    while (p != -1 && get_trans(p, tok) == -1) {
        set_trans(p, tok, cur);
        p = states_[static_cast<size_t>(p)].link;
    }

    if (p == -1) {
        states_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = get_trans(p, tok);
        if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
            states_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(states_.size());
            SamState cloned = states_[static_cast<size_t>(q)];
            cloned.len = states_[static_cast<size_t>(p)].len + 1;
            const size_t cloned_edges = static_cast<size_t>(cloned.inline_deg) +
                                        (cloned.overflow ? cloned.overflow->size() : 0u);
            states_.push_back(std::move(cloned));
            num_transitions_ += cloned_edges;

            while (p != -1 && get_trans(p, tok) == q) {
                set_trans(p, tok, clone);
                p = states_[static_cast<size_t>(p)].link;
            }
            states_[static_cast<size_t>(q)].link   = clone;
            states_[static_cast<size_t>(cur)].link = clone;
        }
    }
    last_ = cur;

    // Bounded O(1) suffix-link propagation for last_end_pos / prev_end_pos / hit_count
    int32_t anc = states_[static_cast<size_t>(cur)].link;
    for (uint32_t step = 0u; anc > 0 && step < kMaxAncPropagate; ++step) {
        SamState& ast = states_[static_cast<size_t>(anc)];
        if (ast.last_end_pos == pos) {
            break;
        }
        if (ast.last_end_pos >= 0 && ast.last_end_pos < pos) {
            ast.prev_end_pos = ast.last_end_pos;
        }
        ast.last_end_pos = pos;
        ast.hit_count   += 1u;
        anc              = ast.link;
    }
}

void SuffixAutomatonDrafter::rebuild_sliding_window() {
    const size_t keep = std::min(
        tape_.size(),
        std::max<size_t>(1u, (cfg_.max_tokens >= 8u) ? (cfg_.max_tokens * 3u) / 4u : (cfg_.max_tokens / 2u))
    );
    std::vector<int32_t> tail_copy;
    if (keep > 0u && keep < cfg_.max_tokens) {
        tail_copy.assign(tape_.end() - static_cast<std::ptrdiff_t>(keep), tape_.end());
    } else if (cfg_.max_tokens > 1u) {
        const size_t k2 = cfg_.max_tokens - 1u;
        tail_copy.assign(tape_.end() - static_cast<std::ptrdiff_t>(k2), tape_.end());
    }

    tape_.clear();
    init_root();
    tape_.reserve(cfg_.max_tokens);
    for (int32_t t : tail_copy) {
        extend_raw(t);
    }
    ++window_rebuilds_;
}

void SuffixAutomatonDrafter::extend(int32_t tok) {
    if (tape_.size() >= cfg_.max_tokens) {
        rebuild_sliding_window();
    }
    extend_raw(tok);
    ++total_tokens_extended_;
}

void SuffixAutomatonDrafter::extend_batch(const int32_t* tokens, size_t count) {
    if (tokens == nullptr || count == 0u) return;
    // Fast-skip if count exceeds max_tokens: only need the last `max_tokens` tokens
    size_t start = 0u;
    if (count > cfg_.max_tokens) {
        total_tokens_extended_ += (count - cfg_.max_tokens);
        start = count - cfg_.max_tokens;
        tape_.clear();
        init_root();
        ++window_rebuilds_;
    }
    for (size_t i = start; i < count; ++i) {
        extend(tokens[i]);
    }
}

int32_t SuffixAutomatonDrafter::pick_valid_end_pos(int32_t state) const noexcept {
    if (state <= 0 || static_cast<size_t>(state) >= states_.size() || tape_.size() < 2u) {
        return -1;
    }
    const SamState& st = states_[static_cast<size_t>(state)];
    const size_t limit = tape_.size() - 1u;
    if (st.last_end_pos >= 0 && static_cast<size_t>(st.last_end_pos) < limit) {
        return st.last_end_pos;
    }
    if (st.prev_end_pos >= 0 && static_cast<size_t>(st.prev_end_pos) < limit) {
        return st.prev_end_pos;
    }
    // Fallback: inspect outgoing SAM transitions for an occurrence ending inside tape_
    int32_t best_pos = -1;
    for (uint8_t i = 0u; i < st.inline_deg; ++i) {
        const int32_t nx = st.inline_edges[i].target;
        if (nx > 0 && static_cast<size_t>(nx) < states_.size()) {
            const int32_t nx_end = states_[static_cast<size_t>(nx)].last_end_pos;
            if (nx_end >= 1 && static_cast<size_t>(nx_end - 1) < limit) {
                best_pos = std::max(best_pos, nx_end - 1);
            }
        }
    }
    if (st.overflow) {
        for (const auto& kv : *st.overflow) {
            const int32_t nx = kv.second;
            if (nx > 0 && static_cast<size_t>(nx) < states_.size()) {
                const int32_t nx_end = states_[static_cast<size_t>(nx)].last_end_pos;
                if (nx_end >= 1 && static_cast<size_t>(nx_end - 1) < limit) {
                    best_pos = std::max(best_pos, nx_end - 1);
                }
            }
        }
    }
    return best_pos;
}

SamDraftResult SuffixAutomatonDrafter::query_continuation(
    int32_t        anchor_tok,
    const int32_t* tail,
    uint32_t       tail_len
) const {
    ++queries_;
    SamDraftResult res{};
    if (tape_.size() < 2u || states_.empty()) {
        return res;
    }

    // Build context tail up to `max_tail_len` ending with `anchor_tok`
    std::vector<int32_t> q_seq;
    q_seq.reserve(cfg_.max_tail_len);
    if (tail != nullptr && tail_len > 0u) {
        const bool tail_ends_with_anchor = (tail[tail_len - 1u] == anchor_tok);
        const uint32_t max_from_tail = tail_ends_with_anchor
            ? cfg_.max_tail_len
            : (cfg_.max_tail_len > 1u ? cfg_.max_tail_len - 1u : 0u);
        const uint32_t take = std::min(tail_len, max_from_tail);
        const uint32_t off  = tail_len - take;
        for (uint32_t i = 0u; i < take; ++i) {
            q_seq.push_back(tail[off + i]);
        }
        if (!tail_ends_with_anchor) {
            q_seq.push_back(anchor_tok);
        }
    } else if (!tape_.empty() && tape_.back() == anchor_tok) {
        const size_t take = std::min<size_t>(tape_.size(), cfg_.max_tail_len);
        q_seq.assign(tape_.end() - static_cast<std::ptrdiff_t>(take), tape_.end());
    } else {
        q_seq.push_back(anchor_tok);
    }

    // Walk SAM forward over `q_seq` to find longest matching suffix state
    int32_t  cur     = 0;
    uint32_t cur_len = 0u;
    for (int32_t tok : q_seq) {
        int32_t nx = get_trans(cur, tok);
        while (cur != -1 && nx == -1) {
            cur     = states_[static_cast<size_t>(cur)].link;
            cur_len = (cur >= 0) ? static_cast<uint32_t>(states_[static_cast<size_t>(cur)].len) : 0u;
            if (cur >= 0) nx = get_trans(cur, tok);
        }
        if (cur == -1) {
            cur     = 0;
            cur_len = 0u;
        } else {
            cur = nx;
            ++cur_len;
        }
    }

    // Find deepest suffix along suffix links that has a valid continuation inside `tape_`
    int32_t valid_state   = -1;
    int32_t valid_end_pos = -1;
    uint32_t valid_len    = 0u;
    while (cur > 0 && cur_len >= cfg_.min_match_len) {
        const int32_t ep = pick_valid_end_pos(cur);
        if (ep >= 0 && static_cast<size_t>(ep) + 1u < tape_.size()) {
            valid_state   = cur;
            valid_end_pos = ep;
            valid_len     = cur_len;
            break;
        }
        cur     = states_[static_cast<size_t>(cur)].link;
        cur_len = (cur > 0) ? static_cast<uint32_t>(states_[static_cast<size_t>(cur)].len) : 0u;
    }

    if (valid_state <= 0 || valid_end_pos < 0) {
        return res;
    }

    ++query_hits_;
    res.matched       = true;
    res.match_len     = valid_len;
    res.matched_state = valid_state;
    res.last_end_pos  = valid_end_pos;
    res.hit_count     = std::max(1u, states_[static_cast<size_t>(valid_state)].hit_count);
    res.confidence    = std::clamp(
        0.52f + 0.07f * static_cast<float>(std::min(valid_len, 6u))
              + 0.03f * static_cast<float>(std::min(res.hit_count, 4u)),
        0.10f, 0.98f
    );

    const size_t draft_avail = std::min<size_t>(
        cfg_.max_draft_len,
        tape_.size() - static_cast<size_t>(valid_end_pos) - 1u
    );
    res.primary_tokens.reserve(draft_avail);
    for (size_t d = 0u; d < draft_avail; ++d) {
        res.primary_tokens.push_back(tape_[static_cast<size_t>(valid_end_pos) + 1u + d]);
    }

    // Collect primary & secondary branch alternatives from SAM outgoing transitions
    // along the primary path, plus any distinct earlier occurrence at `prev_end_pos`
    std::vector<Edge> edges;
    int32_t walk_state = valid_state;
    const size_t branch_scan_depths = std::min<size_t>(res.primary_tokens.size(), 4u);
    for (size_t d = 0u; d < branch_scan_depths && walk_state > 0; ++d) {
        collect_outgoing(walk_state, edges);
        const int32_t prim_tok = res.primary_tokens[d];
        for (const Edge& e : edges) {
            if (e.tok == prim_tok || e.target <= 0) continue;
            const SamState& dst = states_[static_cast<size_t>(e.target)];
            SamBranchCandidate bc{};
            bc.fork_depth = static_cast<uint32_t>(d + 1u);
            bc.token_id   = e.tok;
            bc.hit_count  = std::max(1u, dst.hit_count);
            bc.end_pos    = dst.last_end_pos;
            bc.confidence = std::clamp(
                res.confidence * (0.62f + 0.05f * static_cast<float>(std::min(bc.hit_count, 3u))) *
                std::pow(0.90f, static_cast<float>(d)),
                0.05f, 0.92f
            );
            // Extract 1-2 continuation tokens following this branch occurrence if in tape_
            if (dst.last_end_pos >= 0 && static_cast<size_t>(dst.last_end_pos) + 1u < tape_.size()) {
                const size_t rem_depth = std::min<size_t>(2u, cfg_.max_draft_len - bc.fork_depth);
                const size_t max_add = std::min(
                    rem_depth, tape_.size() - static_cast<size_t>(dst.last_end_pos) - 1u
                );
                for (size_t k = 0u; k < max_add; ++k) {
                    bc.continuation.push_back(
                        tape_[static_cast<size_t>(dst.last_end_pos) + 1u + k]
                    );
                }
            }
            res.branches.push_back(std::move(bc));
        }
        walk_state = get_trans(walk_state, prim_tok);
    }

    // Also inspect `prev_end_pos` of `valid_state` in case its divergence was not captured
    const int32_t prev_ep = states_[static_cast<size_t>(valid_state)].prev_end_pos;
    if (prev_ep >= 0 && prev_ep != valid_end_pos &&
        static_cast<size_t>(prev_ep) + 1u < tape_.size()) {
        for (size_t d = 0u; d < branch_scan_depths; ++d) {
            const size_t idx_p = static_cast<size_t>(prev_ep) + 1u + d;
            if (idx_p >= tape_.size()) break;
            const int32_t cand_tok = tape_[idx_p];
            if (cand_tok != res.primary_tokens[d]) {
                bool dup = false;
                for (const auto& ex : res.branches) {
                    if (ex.fork_depth == static_cast<uint32_t>(d + 1u) &&
                        ex.token_id == cand_tok) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    SamBranchCandidate bc{};
                    bc.fork_depth = static_cast<uint32_t>(d + 1u);
                    bc.token_id   = cand_tok;
                    bc.hit_count  = 1u;
                    bc.end_pos    = static_cast<int32_t>(idx_p);
                    bc.confidence = std::clamp(res.confidence * 0.68f, 0.05f, 0.90f);
                    if (idx_p + 1u < tape_.size()) {
                        bc.continuation.push_back(tape_[idx_p + 1u]);
                    }
                    res.branches.push_back(std::move(bc));
                }
                break;
            }
        }
    }

    std::sort(res.branches.begin(), res.branches.end(),
        [](const SamBranchCandidate& a, const SamBranchCandidate& b) {
            if (a.hit_count != b.hit_count) return a.hit_count > b.hit_count;
            if (a.fork_depth != b.fork_depth) return a.fork_depth < b.fork_depth;
            return a.end_pos > b.end_pos;
        });
    if (res.branches.size() > cfg_.max_branch_candidates) {
        res.branches.resize(cfg_.max_branch_candidates);
    }
    return res;
}

SpecTreePlan SuffixAutomatonDrafter::draft_standalone_tree(
    int32_t        anchor_tok,
    const int32_t* tail,
    uint32_t       tail_len,
    uint32_t       max_nodes
) const {
    SpecTreePlan plan{};
    const uint32_t cap = std::clamp(max_nodes, 1u, kMaxSpecTreeNodes);

    plan.nodes[0] = SpecTreeNode{anchor_tok, -1, 0u, 1.0f, true};
    plan.num_nodes = 1u;

    const SamDraftResult res = query_continuation(anchor_tok, tail, tail_len);
    if (!res.matched || res.primary_tokens.empty()) {
        finalize_spec_tree_masks_and_taps(plan);
        return plan;
    }

    // Reserve `kMaxSpecTreeDepth - 1` (5) maximum draft depth for `SpecTreePlan`
    // so `ancestors` and `8x8` causal masks remain 100% exact.
    constexpr uint32_t kMaxPlanDraftDepth = kMaxSpecTreeDepth - 1u; // 5
    const uint32_t prim_cap = std::min<uint32_t>({
        kMaxPlanDraftDepth,
        cap - 1u,
        static_cast<uint32_t>(res.primary_tokens.size())
    });

    std::array<int32_t, kMaxSpecTreeDepth> primary_idx = {0, -1, -1, -1, -1, -1};
    float cum = 1.0f;
    for (uint32_t d = 1u; d <= prim_cap && plan.num_nodes < cap; ++d) {
        cum *= std::clamp(res.confidence - 0.03f * static_cast<float>(d - 1u), 0.15f, 0.98f);
        const uint32_t idx = plan.num_nodes++;
        plan.nodes[idx] = SpecTreeNode{
            res.primary_tokens[d - 1u],
            primary_idx[d - 1u],
            d,
            cum,
            true
        };
        primary_idx[d] = static_cast<int32_t>(idx);
    }

    auto has_sibling = [&](int32_t parent_idx, int32_t tok) -> bool {
        for (uint32_t i = 1u; i < plan.num_nodes; ++i) {
            if (plan.nodes[i].parent_idx == parent_idx && plan.nodes[i].token_id == tok) {
                return true;
            }
        }
        return false;
    };

    for (const auto& br : res.branches) {
        if (plan.num_nodes >= cap) break;
        if (br.fork_depth < 1u || br.fork_depth > kMaxPlanDraftDepth) continue;
        const int32_t parent = primary_idx[br.fork_depth - 1u];
        if (parent < 0 || has_sibling(parent, br.token_id)) continue;

        const float parent_conf = plan.nodes[static_cast<size_t>(parent)].cumulative_conf;
        const float fork_conf   = std::clamp(parent_conf * br.confidence, 0.05f, 0.95f);
        const uint32_t f_idx    = plan.num_nodes++;
        plan.nodes[f_idx] = SpecTreeNode{
            br.token_id, parent, br.fork_depth, fork_conf, false
        };

        if (!br.continuation.empty() && plan.num_nodes < cap &&
            br.fork_depth + 1u <= kMaxPlanDraftDepth) {
            const float c_conf = std::clamp(fork_conf * 0.80f, 0.04f, 0.90f);
            const uint32_t c_idx = plan.num_nodes++;
            plan.nodes[c_idx] = SpecTreeNode{
                br.continuation[0], static_cast<int32_t>(f_idx), br.fork_depth + 1u, c_conf, false
            };
        }
    }

    finalize_spec_tree_masks_and_taps(plan);
    return plan;
}

uint32_t SuffixAutomatonDrafter::fuse_into_dmtp5_tree(
    SpecTreePlan&  plan,
    const int32_t* tail,
    uint32_t       tail_len,
    uint32_t       max_nodes
) const {
    if (plan.num_nodes == 0u) return 0u;
    const uint32_t cap = std::clamp(max_nodes, 1u, kMaxSpecTreeNodes);
    const int32_t anchor_tok = plan.nodes[0].token_id;

    const SamDraftResult res = query_continuation(anchor_tok, tail, tail_len);
    if (!res.matched || res.match_len < cfg_.fuse_min_match_len || res.primary_tokens.empty()) {
        return 0u;
    }

    finalize_spec_tree_masks_and_taps(plan);
    constexpr uint32_t kMaxPlanDraftDepth = kMaxSpecTreeDepth - 1u; // 5

    // Map existing primary-like chain from root (0)
    std::array<int32_t, kMaxSpecTreeDepth> chain_idx = {0, -1, -1, -1, -1, -1};
    for (uint32_t i = 1u; i < plan.num_nodes; ++i) {
        if (plan.nodes[i].is_primary_chain && plan.nodes[i].depth <= kMaxPlanDraftDepth) {
            const uint32_t d = plan.nodes[i].depth;
            if (chain_idx[d] < 0) chain_idx[d] = static_cast<int32_t>(i);
        }
    }

    auto has_child = [&](int32_t parent_idx, int32_t tok) -> int32_t {
        for (uint32_t i = 1u; i < plan.num_nodes; ++i) {
            if (plan.nodes[i].parent_idx == parent_idx && plan.nodes[i].token_id == tok) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    };

    // Determine longest matching prefix between plan's primary path and SAM's primary continuation
    int32_t  attach_parent = 0;
    uint32_t start_d       = 0u; // index into res.primary_tokens
    for (uint32_t d = 0u; d < std::min<uint32_t>(kMaxPlanDraftDepth, static_cast<uint32_t>(res.primary_tokens.size())); ++d) {
        const int32_t match_child = has_child(attach_parent, res.primary_tokens[d]);
        if (match_child >= 0) {
            attach_parent = match_child;
            start_d       = d + 1u;
        } else {
            break;
        }
    }

    struct GraftSpec {
        int32_t  token_id        = 0;
        int32_t  parent_node_idx = -1; // >= 0: existing node; < 0: previous graft in list
        uint32_t depth           = 1u;
        float    conf            = 0.5f;
    };
    std::vector<GraftSpec> grafts;
    if (start_d < res.primary_tokens.size() &&
        plan.nodes[static_cast<size_t>(attach_parent)].depth < kMaxPlanDraftDepth) {
        const uint32_t base_depth = plan.nodes[static_cast<size_t>(attach_parent)].depth;
        const float    base_conf  = plan.nodes[static_cast<size_t>(attach_parent)].cumulative_conf;
        float running_conf = base_conf;
        const uint32_t max_steps = std::min<uint32_t>(
            kMaxPlanDraftDepth - base_depth,
            static_cast<uint32_t>(res.primary_tokens.size()) - start_d
        );
        for (uint32_t s = 0u; s < max_steps && grafts.size() < 2u; ++s) {
            running_conf = std::clamp(running_conf * res.confidence, 0.10f, 0.96f);
            GraftSpec g{};
            g.token_id        = res.primary_tokens[start_d + s];
            g.parent_node_idx = (s == 0u) ? attach_parent : -static_cast<int32_t>(s);
            g.depth           = base_depth + s + 1u;
            g.conf            = running_conf;
            grafts.push_back(g);
        }
    }

    // If SAM primary path matched plan completely, try secondary SAM branch forks
    if (grafts.empty()) {
        for (const auto& br : res.branches) {
            if (br.fork_depth < 1u || br.fork_depth > kMaxPlanDraftDepth) continue;
            // Walk along matched primary path to `br.fork_depth - 1`
            int32_t p = 0;
            bool ok = true;
            for (uint32_t d = 0u; d + 1u < br.fork_depth; ++d) {
                p = (d < res.primary_tokens.size()) ? has_child(p, res.primary_tokens[d]) : -1;
                if (p < 0) { ok = false; break; }
            }
            if (!ok || has_child(p, br.token_id) >= 0) continue;
            GraftSpec g{};
            g.token_id        = br.token_id;
            g.parent_node_idx = p;
            g.depth           = br.fork_depth;
            g.conf            = std::clamp(
                plan.nodes[static_cast<size_t>(p)].cumulative_conf * br.confidence,
                0.10f, 0.95f
            );
            grafts.push_back(g);
            break;
        }
    }

    if (grafts.empty()) return 0u;

    auto has_kept_child = [&](uint32_t idx, const std::vector<uint32_t>& dropped) -> bool {
        for (uint32_t u = 1u; u < plan.num_nodes; ++u) {
            if (u == idx) continue;
            if (std::find(dropped.begin(), dropped.end(), u) != dropped.end()) continue;
            if (plan.nodes[u].parent_idx == static_cast<int32_t>(idx)) return true;
        }
        return false;
    };

    // Pre-reserve target slots in strictly ascending slot index order so
    // chained grafts (`grafts[0] -> grafts[1]`) always satisfy `parent_idx < slot`.
    std::vector<uint32_t> target_slots;
    target_slots.reserve(grafts.size());

    // First consume any unused slots (< cap)
    uint32_t next_free = plan.num_nodes;
    while (target_slots.size() < grafts.size() && next_free < cap) {
        if (static_cast<int32_t>(next_free) > grafts[target_slots.size()].parent_node_idx) {
            target_slots.push_back(next_free);
        }
        ++next_free;
    }

    // If still short, collect replaceable low-confidence slots (prioritizing 6..7)
    // iterating downward so a child leaf (7) can be picked alongside its parent (6).
    if (target_slots.size() < grafts.size()) {
        std::vector<uint32_t> repl_slots;
        const size_t need = grafts.size() - target_slots.size();
        for (int pass = 0; pass < 2 && repl_slots.size() < need; ++pass) {
            const uint32_t lo = (pass == 0) ? std::min<uint32_t>(6u, cap) : 1u;
            for (int32_t s = static_cast<int32_t>(plan.num_nodes) - 1;
                 s >= static_cast<int32_t>(lo) && repl_slots.size() < need; --s) {
                const uint32_t su = static_cast<uint32_t>(s);
                if (std::find(repl_slots.begin(), repl_slots.end(), su) != repl_slots.end()) continue;
                if (plan.nodes[su].is_primary_chain && su < 6u) continue;
                if (has_kept_child(su, repl_slots)) continue;
                const bool acceptable = (pass == 0 && su >= 6u &&
                                         (!plan.nodes[su].is_primary_chain ||
                                          plan.nodes[su].cumulative_conf < grafts[0].conf)) ||
                                        (pass == 1 && plan.nodes[su].cumulative_conf < grafts[0].conf);
                if (acceptable) {
                    repl_slots.push_back(su);
                }
            }
        }
        std::sort(repl_slots.begin(), repl_slots.end());
        for (uint32_t su : repl_slots) {
            if (target_slots.size() < grafts.size()) {
                target_slots.push_back(su);
            }
        }
    }

    std::sort(target_slots.begin(), target_slots.end());

    uint32_t grafted_count = 0u;
    std::vector<int32_t> placed_slot(grafts.size(), -1);
    const size_t count_to_place = std::min(grafts.size(), target_slots.size());
    for (size_t gi = 0u; gi < count_to_place; ++gi) {
        const GraftSpec& g = grafts[gi];
        const int32_t resolved_parent = (g.parent_node_idx >= 0)
            ? g.parent_node_idx
            : placed_slot[static_cast<size_t>(-g.parent_node_idx - 1)];
        const uint32_t slot = target_slots[gi];
        if (resolved_parent < 0 || resolved_parent >= static_cast<int32_t>(slot)) break;

        if (slot >= plan.num_nodes) {
            plan.num_nodes = slot + 1u;
        }
        plan.nodes[slot] = SpecTreeNode{
            g.token_id, resolved_parent, g.depth, g.conf, false
        };
        placed_slot[gi] = static_cast<int32_t>(slot);
        ++grafted_count;
    }

    if (grafted_count > 0u) {
        finalize_spec_tree_masks_and_taps(plan);
    }
    return grafted_count;
}

SamStats SuffixAutomatonDrafter::stats() const noexcept {
    SamStats st{};
    st.tape_size             = tape_.size();
    st.num_states            = states_.size();
    st.num_transitions       = num_transitions_;
    st.total_tokens_extended = total_tokens_extended_;
    st.window_rebuilds       = window_rebuilds_;
    st.queries               = queries_;
    st.query_hits            = query_hits_;
    st.gpu_vram_bytes        = 0u;
    return st;
}

int32_t SuffixAutomatonDrafter::state_link(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    return states_[static_cast<size_t>(state)].link;
}

int32_t SuffixAutomatonDrafter::state_len(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    return states_[static_cast<size_t>(state)].len;
}

int32_t SuffixAutomatonDrafter::state_last_end_pos(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    return states_[static_cast<size_t>(state)].last_end_pos;
}

uint32_t SuffixAutomatonDrafter::state_hit_count(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return 0u;
    return states_[static_cast<size_t>(state)].hit_count;
}

int32_t SuffixAutomatonDrafter::transition(int32_t state, int32_t tok) const noexcept {
    return get_trans(state, tok);
}

int32_t SuffixAutomatonDrafter::find_pattern_state(const int32_t* seq, uint32_t len) const noexcept {
    if (states_.empty()) return -1;
    int32_t cur = 0;
    for (uint32_t i = 0u; i < len; ++i) {
        cur = get_trans(cur, seq[i]);
        if (cur < 0) return -1;
    }
    return cur;
}

} // namespace strata::nemochonk
