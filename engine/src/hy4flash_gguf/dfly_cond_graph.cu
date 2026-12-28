// Cleanroom C8: CUDA 13 Conditional-Graph Device-Side DflyDrafter Loop + 2-Branch Confidence Tree.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/dfly_cond_graph.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace strata::hy4_flash::dfly_cond {
namespace {

std::atomic<std::uint64_t> g_cond_launches{0};
std::atomic<std::uint64_t> g_cond_rounds{0};
std::atomic<std::uint64_t> g_cond_tokens{0};
std::atomic<std::uint64_t> g_tree_rounds{0};
std::atomic<std::uint64_t> g_sec_accepts{0};
std::atomic<std::uint64_t> g_fallback_launches{0};
std::atomic<std::uint64_t> g_host_syncs_saved{0};
std::atomic<std::uint64_t> g_cuda13_if_captures{0};
std::atomic<std::uint64_t> g_gpu_greedy_verify_rounds{0};
std::atomic<std::uint64_t> g_d2h_logits_bytes_saved{0};

__device__ __forceinline__ double splitmix64_unit(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

/// Device-side exact counterpart to `select_two_branch_fork_top2` (`dfly_tree.hpp`).
/// Single-thread kernel (16-node metadata takes < 1 us, 0 B stack spills).
__global__ void __launch_bounds__(32) k_build_tree_plan(
    const DevLoopState* __restrict__ state,
    const std::int32_t* __restrict__ tok1,
    const float* __restrict__ p1,
    const std::int32_t* __restrict__ tok2,
    const float* __restrict__ p2,
    int draft_k,
    int max_nodes,
    int enable_tree,
    int max_fork_step,
    float max_primary_prob,
    float min_alt_prob,
    float min_ev_gain,
    DevTreePlan* __restrict__ plan) {
    if (threadIdx.x != 0) return;

    const int budget = max(1, min(max_nodes, kMaxTreeNodes));
    const int rem_cap = max(0, state->remaining - 1);
    const int pos_cap = max(0, state->max_pos - state->base_pos - 1);
    const int max_r = min(min(draft_k, budget - 1), min(rem_cap, pos_cap));
    const int R = max(0, max_r);

    plan->T = 1;
    plan->fork_depth = -1;
    plan->fork_parent = -1;
    plan->branch1_len = 0;
    plan->branch2_len = 0;
    plan->is_tree = 0;
    plan->tok[0] = state->anchor_tok;
    plan->parent[0] = -1;
    plan->depth[0] = 0;
    plan->anc_mask[0] = 0u;
    plan->cond_prob[0] = 1.0f;
    plan->reach[0] = 1.0f;

    if (R == 0 || tok1 == nullptr || p1 == nullptr) return;

    __shared__ float pri_reach[kMaxTreeNodes];
    float r = 1.0f;
    int best_step = -1;
    double best_ev = 0.0;
    const int fork_lim = min(max_fork_step, R - 1);
    const bool allow_fork = (enable_tree != 0) && (tok2 != nullptr) && (p2 != nullptr);

    for (int i = 0; i < R; ++i) {
        const float cp1 = fminf(1.0f, fmaxf(0.0f, p1[i]));
        if (allow_fork && i <= fork_lim) {
            const float cp2 = fminf(1.0f, fmaxf(0.0f, p2[i]));
            const std::int32_t alt = tok2[i];
            if (cp1 <= max_primary_prob && cp2 >= min_alt_prob && alt >= 0 && alt != tok1[i]) {
                const double ev = static_cast<double>(r) * static_cast<double>(cp2);
                if (ev > best_ev) {
                    best_ev = ev;
                    best_step = i;
                }
            }
        }
        r *= cp1;
        pri_reach[i] = r;
    }

    int b1_keep = R;
    int b2_keep = 0;
    if (allow_fork && best_step >= 0 && best_ev >= static_cast<double>(min_ev_gain)) {
        if (1 + R + 1 <= budget && (state->base_pos + 1 + R + 1 <= state->max_pos)) {
            b2_keep = 1;
        } else if (R >= 2 && best_step < R - 1 &&
                   (best_ev - static_cast<double>(pri_reach[R - 1])) > static_cast<double>(min_ev_gain)) {
            b1_keep = R - 1;
            b2_keep = 1;
        }
    }

    float r_emit = 1.0f;
    for (int i = 0; i < b1_keep; ++i) {
        const int u = i + 1;
        const float cp1 = fminf(1.0f, fmaxf(0.0f, p1[i]));
        r_emit *= cp1;
        plan->tok[u] = tok1[i];
        plan->parent[u] = i;
        plan->depth[u] = u;
        plan->anc_mask[u] = plan->anc_mask[i] | (1u << i);
        plan->cond_prob[u] = cp1;
        plan->reach[u] = r_emit;
    }
    plan->branch1_len = b1_keep;
    int T = 1 + b1_keep;

    if (b2_keep > 0 && T < budget) {
        const int u = T;
        const int p0 = best_step;
        const float cp2 = fminf(1.0f, fmaxf(0.0f, p2[best_step]));
        plan->fork_depth = best_step;
        plan->fork_parent = p0;
        plan->tok[u] = tok2[best_step];
        plan->parent[u] = p0;
        plan->depth[u] = plan->depth[p0] + 1;
        plan->anc_mask[u] = plan->anc_mask[p0] | (1u << p0);
        plan->cond_prob[u] = cp2;
        plan->reach[u] = plan->reach[p0] * cp2;
        plan->branch2_len = 1;
        plan->is_tree = 1;
        T = u + 1;
    }
    plan->T = T;
}

/// 100% lossless (`TVD = 0`) device-side tree verification kernel (greedy & exact stochastic).
/// Matches `verify_tree_greedy`, `verify_tree_stochastic`, and `build_tree_commit_plan` bit-for-bit!
__global__ void __launch_bounds__(32) k_verify_tree_lossless(
    DevLoopState* __restrict__ state,
    const DevTreePlan* __restrict__ plan,
    const std::int32_t* __restrict__ target_argmax,
    const float* __restrict__ target_probs,
    int vocab_size,
    int stochastic,
    const std::int32_t* __restrict__ stops,
    int n_stops,
    DevTreeVerdict* __restrict__ v) {
    if (threadIdx.x != 0) return;

    const int T = max(1, min(plan->T, kMaxTreeNodes));
    v->accepted_drafts = 0;
    v->emitted_count = 0;
    v->took_secondary = 0;
    v->stopped = 0;
    v->nonfinite = 0;
    v->path[0] = 0;

    if (stochastic == 0 || target_probs == nullptr || vocab_size <= 0) {
        // Bit-exact greedy tree verification matching `verify_tree_greedy`.
        v->emitted[0] = target_argmax[0];
        v->emitted_count = 1;
        int u = 0;
        while (true) {
            const std::int32_t target = target_argmax[u];
            int match = -1;
            for (int c = u + 1; c < T; ++c) {
                if (plan->parent[c] == u && plan->tok[c] == target) {
                    match = c;
                    break;
                }
            }
            if (match < 0) break;
            if (match > plan->branch1_len) v->took_secondary = 1;
            ++v->accepted_drafts;
            v->path[v->accepted_drafts] = match;
            v->emitted[v->accepted_drafts] = target_argmax[match];
            v->emitted_count = v->accepted_drafts + 1;
            u = match;
        }
    } else {
        // Exact TVD=0 disjoint-mass multi-branch tree verification matching `verify_tree_stochastic`.
        __shared__ int child_nodes[kMaxTreeNodes];
        __shared__ std::int32_t child_toks[kMaxTreeNodes];
        __shared__ double child_probs[kMaxTreeNodes];
        std::uint64_t rng = state->rng_state;
        int u = 0;
        while (true) {
            const float* p_row = target_probs + static_cast<std::size_t>(u) * static_cast<std::size_t>(vocab_size);
            int n_ch = 0;
            double child_mass = 0.0;

            for (int c = u + 1; c < T; ++c) {
                if (plan->parent[c] != u) continue;
                const std::int32_t ctok = plan->tok[c];
                if (ctok < 0 || ctok >= vocab_size) continue;
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == ctok) { dup = true; break; }
                }
                if (dup) continue;
                const float pv_f = p_row[ctok];
                if (!isfinite(pv_f)) { v->nonfinite = 1; break; }
                const double pv = fmax(0.0, static_cast<double>(pv_f));
                child_nodes[n_ch] = c;
                child_toks[n_ch] = ctok;
                child_probs[n_ch] = pv;
                child_mass += pv;
                ++n_ch;
            }
            if (v->nonfinite) {
                if (v->emitted_count == 0) { v->emitted[0] = 0; v->emitted_count = 1; }
                break;
            }

            const double r_draw = splitmix64_unit(rng);
            int acc_child = -1;
            if (n_ch > 0 && r_draw < child_mass) {
                double cum = 0.0;
                for (int j = 0; j < n_ch; ++j) {
                    cum += child_probs[j];
                    if (r_draw < cum) { acc_child = child_nodes[j]; break; }
                }
                if (acc_child < 0) acc_child = child_nodes[n_ch - 1];
            }

            if (acc_child >= 0) {
                if (acc_child > plan->branch1_len) v->took_secondary = 1;
                v->emitted[v->emitted_count++] = plan->tok[acc_child];
                ++v->accepted_drafts;
                v->path[v->accepted_drafts] = acc_child;
                u = acc_child;
                continue;
            }

            // Sample bonus/correction token from exact residual target distribution over non-children.
            double rem_sum = 0.0;
            for (int tok = 0; tok < vocab_size; ++tok) {
                bool is_ch = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { is_ch = true; break; }
                }
                if (!is_ch) rem_sum += fmax(0.0, static_cast<double>(p_row[tok]));
            }
            std::int32_t bonus = 0;
            if (rem_sum > 0.0) {
                const double target_cdf = splitmix64_unit(rng) * rem_sum;
                double acc = 0.0;
                for (int tok = 0; tok < vocab_size; ++tok) {
                    bool is_ch = false;
                    for (int j = 0; j < n_ch; ++j) {
                        if (child_toks[j] == tok) { is_ch = true; break; }
                    }
                    if (is_ch) continue;
                    const double pv = fmax(0.0, static_cast<double>(p_row[tok]));
                    if (pv > 0.0) {
                        acc += pv;
                        bonus = tok;
                        if (acc >= target_cdf) break;
                    }
                }
            } else {
                float best = p_row[0];
                for (int tok = 1; tok < vocab_size; ++tok) {
                    if (p_row[tok] > best) { best = p_row[tok]; bonus = tok; }
                }
            }
            v->emitted[v->emitted_count++] = bonus;
            break;
        }
        state->rng_state = rng;
    }

    // Enforce remaining-token cap & stop-token truncation.
    if (v->emitted_count > state->remaining) {
        v->emitted_count = max(1, state->remaining);
        v->accepted_drafts = v->emitted_count - 1;
    }
    if (stops != nullptr && n_stops > 0) {
        for (int k = 0; k < v->emitted_count; ++k) {
            const std::int32_t tk = v->emitted[k];
            for (int s = 0; s < n_stops; ++s) {
                if (tk == stops[s]) {
                    v->emitted_count = k + 1;
                    v->accepted_drafts = k;
                    v->stopped = 1;
                    break;
                }
            }
            if (v->stopped) break;
        }
    }

    // Build topological in-place KV compaction plan (`path[k] >= k` ascending order is strictly safe!).
    v->copy_count = 0;
    for (int k = 1; k < v->emitted_count; ++k) {
        const std::int32_t node = v->path[k];
        if (node != k) {
            v->copy_src[v->copy_count] = node;
            v->copy_dst[v->copy_count] = k;
            ++v->copy_count;
        }
    }
    v->last_node = v->path[v->emitted_count - 1];
    v->next_pos  = state->base_pos + v->emitted_count;
    v->next_tok  = v->emitted[v->emitted_count - 1];
}

/// Safe in-place topological KV compaction kernel (`src > dst`, sequential across copy_count <= 15).
__global__ void __launch_bounds__(256) k_compact_kv_rows(
    float* __restrict__ kv_buf,
    int kv_dim,
    const DevTreeVerdict* __restrict__ v,
    std::int32_t base_pos_override,
    const DevLoopState* __restrict__ state) {
    if (kv_buf == nullptr) return;
    const int n_copies = v->copy_count;
    if (n_copies <= 0) return;
    const std::int32_t base_pos = (state != nullptr) ? state->base_pos : base_pos_override;
    for (int c = 0; c < n_copies; ++c) {
        const std::size_t src_row = static_cast<std::size_t>(base_pos + v->copy_src[c]);
        const std::size_t dst_row = static_cast<std::size_t>(base_pos + v->copy_dst[c]);
        const float* src = kv_buf + src_row * static_cast<std::size_t>(kv_dim);
        float* dst       = kv_buf + dst_row * static_cast<std::size_t>(kv_dim);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim; i += gridDim.x * blockDim.x) {
            dst[i] = src[i];
        }
        // Note: gridDim.x == 1 ensures in-block order across consecutive copy ops with __syncthreads()!
        __syncthreads();
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
__global__ void __launch_bounds__(32) k_cond_set_compact_if(
    const DevTreeVerdict* __restrict__ v,
    cudaGraphConditionalHandle compact_handle) {
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(compact_handle, v->copy_count > 0 ? 1u : 0u);
    }
}

__global__ void __launch_bounds__(32) k_cond_commit_step_cuda13(
    DevLoopState* __restrict__ s,
    const DevTreePlan* __restrict__ plan,
    const DevTreeVerdict* __restrict__ v,
    CondLoopOutput* __restrict__ out,
    int max_rounds,
    cudaGraphConditionalHandle repeat_handle) {
    if (threadIdx.x != 0) return;

    const int n_emit = v->emitted_count;
    for (int i = 0; i < n_emit; ++i) {
        const int idx = s->produced + i;
        if (idx < kMaxOutputTok) out->tokens[idx] = v->emitted[i];
    }
    s->base_pos       = v->next_pos;
    s->anchor_tok     = v->next_tok;
    s->produced      += n_emit;
    s->remaining     -= n_emit;
    s->accepted_total += v->accepted_drafts;
    s->offered_total  += max(0, plan->T - 1);
    s->rounds        += 1;
    if (plan->is_tree) s->tree_rounds += 1;
    if (v->took_secondary) s->secondary_hits += 1;
    s->stopped        = v->stopped;
    s->nonfinite      = v->nonfinite;

    __threadfence_system();
    out->count = static_cast<std::uint32_t>(s->produced);

    const bool keep_going = (!s->stopped) && (!s->nonfinite) && (out->cancel == 0u) &&
                            (s->remaining > 0) && (s->base_pos < s->max_pos) &&
                            (s->rounds < max_rounds) && (s->produced < kMaxOutputTok);
    if (!keep_going) {
        __threadfence_system();
        out->finished = 1u;
    }
    cudaGraphSetConditional(repeat_handle, keep_going ? 1u : 0u);
}
#endif

__global__ void __launch_bounds__(32) k_cond_commit_step_fallback(
    DevLoopState* __restrict__ s,
    const DevTreePlan* __restrict__ plan,
    const DevTreeVerdict* __restrict__ v,
    CondLoopOutput* __restrict__ out,
    int max_rounds,
    std::int32_t* __restrict__ continue_flag) {
    if (threadIdx.x != 0) return;

    const int n_emit = v->emitted_count;
    for (int i = 0; i < n_emit; ++i) {
        const int idx = s->produced + i;
        if (idx < kMaxOutputTok) out->tokens[idx] = v->emitted[i];
    }
    s->base_pos       = v->next_pos;
    s->anchor_tok     = v->next_tok;
    s->produced      += n_emit;
    s->remaining     -= n_emit;
    s->accepted_total += v->accepted_drafts;
    s->offered_total  += max(0, plan->T - 1);
    s->rounds        += 1;
    if (plan->is_tree) s->tree_rounds += 1;
    if (v->took_secondary) s->secondary_hits += 1;
    s->stopped        = v->stopped;
    s->nonfinite      = v->nonfinite;

    __threadfence_system();
    out->count = static_cast<std::uint32_t>(s->produced);

    const bool keep_going = (!s->stopped) && (!s->nonfinite) && (out->cancel == 0u) &&
                            (s->remaining > 0) && (s->base_pos < s->max_pos) &&
                            (s->rounds < max_rounds) && (s->produced < kMaxOutputTok);
    *continue_flag = keep_going ? 1 : 0;
    if (!keep_going) {
        __threadfence_system();
        out->finished = 1u;
    }
}

}  // namespace

bool compiled_with_cuda13_cond_graphs() noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    return true;
#else
    return false;
#endif
}

void launch_build_tree_plan(const DevLoopState* d_state, const std::int32_t* d_tok1, const float* d_p1,
                            const std::int32_t* d_tok2, const float* d_p2, int draft_k,
                            bool enable_tree, const DflyForkConfig& cfg,
                            DevTreePlan* d_plan, void* stream) {
    k_build_tree_plan<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_state, d_tok1, d_p1, d_tok2, d_p2, draft_k, cfg.max_nodes,
        enable_tree ? 1 : 0, cfg.max_fork_step, cfg.max_primary_prob,
        cfg.min_alt_prob, cfg.min_ev_gain, d_plan);
}

void launch_verify_tree(const DevLoopState* d_state, const DevTreePlan* d_plan,
                        const std::int32_t* d_target_argmax, const float* d_target_probs,
                        int vocab_size, bool stochastic,
                        const std::int32_t* d_stops, int n_stops,
                        DevTreeVerdict* d_verdict, void* stream) {
    k_verify_tree_lossless<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        const_cast<DevLoopState*>(d_state), d_plan, d_target_argmax, d_target_probs,
        vocab_size, stochastic ? 1 : 0, d_stops, n_stops, d_verdict);
}

void launch_compact_kv_rows(float* d_kv_buf, int kv_dim, const DevTreeVerdict* d_verdict,
                            std::int32_t base_pos_override, const DevLoopState* d_state, void* stream) {
    if (!d_kv_buf || kv_dim <= 0) return;
    k_compact_kv_rows<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_kv_buf, kv_dim, d_verdict, base_pos_override, d_state);
}

// -------------------------------------------------------------------------------------------------
// DflyCondGraphRunner Implementation
// -------------------------------------------------------------------------------------------------

struct DflyCondGraphRunner::Impl {
    CondLoopConfig cfg{};
    bool use_cuda13 = false;

    cudaStream_t run_stream = nullptr;
    cudaStream_t body_stream = nullptr;
    cudaStream_t if_stream = nullptr;
    cudaGraph_t root_graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    DevLoopState* d_state = nullptr;
    DevTreePlan* d_plan = nullptr;
    DevTreeVerdict* d_verdict = nullptr;
    std::int32_t* d_stops = nullptr;
    int n_stops = 0;

    DevDraftProposal d_prop{};
    float* d_kv_buf = nullptr;

    CondLoopOutput* h_out = nullptr;
    CondLoopOutput* d_out = nullptr;
    std::int32_t* h_continue = nullptr;
    std::int32_t* d_continue = nullptr;

    CaptureSubgraphFn cap_propose;
    CaptureSubgraphFn cap_verify;

    void cleanup() {
        if (h_out) h_out->cancel = 1u;
        if (run_stream) cudaStreamSynchronize(run_stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (root_graph) cudaGraphDestroy(root_graph);
        if (if_stream) cudaStreamDestroy(if_stream);
        if (body_stream) cudaStreamDestroy(body_stream);
        if (run_stream) cudaStreamDestroy(run_stream);
        if (d_state) cudaFree(d_state);
        if (d_plan) cudaFree(d_plan);
        if (d_verdict) cudaFree(d_verdict);
        if (d_stops) cudaFree(d_stops);
        if (d_prop.tok1) cudaFree(d_prop.tok1);
        if (d_prop.p1) cudaFree(d_prop.p1);
        if (d_prop.tok2) cudaFree(d_prop.tok2);
        if (d_prop.p2) cudaFree(d_prop.p2);
        if (d_prop.target_argmax) cudaFree(d_prop.target_argmax);
        if (d_prop.target_probs) cudaFree(d_prop.target_probs);
        if (h_out) cudaFreeHost(h_out);
        if (h_continue) cudaFreeHost(h_continue);
        exec = nullptr; root_graph = nullptr;
        run_stream = body_stream = if_stream = nullptr;
        d_state = nullptr; d_plan = nullptr; d_verdict = nullptr; d_stops = nullptr;
        d_prop = DevDraftProposal{};
        h_out = d_out = nullptr;
        h_continue = d_continue = nullptr;
    }

    ~Impl() { cleanup(); }
};

DflyCondGraphRunner::~DflyCondGraphRunner() { destroy(); }

void DflyCondGraphRunner::destroy() {
    delete impl_;
    impl_ = nullptr;
}

bool DflyCondGraphRunner::using_cuda13_cond_graph() const noexcept {
    return impl_ != nullptr && impl_->use_cuda13;
}

bool DflyCondGraphRunner::build(const CondLoopConfig& cfg,
                                const CaptureSubgraphFn& capture_propose,
                                const CaptureSubgraphFn& capture_verify,
                                float* d_kv_buf,
                                const std::vector<std::int32_t>& stop_tokens,
                                std::string& err) {
    destroy();
    if (!capture_propose || !capture_verify) {
        err = "DflyCondGraphRunner::build: propose and verify capture callbacks are required";
        return false;
    }
    auto* st = new Impl();
    st->cfg = cfg;
    st->d_kv_buf = d_kv_buf;
    st->cap_propose = capture_propose;
    st->cap_verify = capture_verify;

    auto fail = [&](const char* msg, cudaError_t e) {
        err = std::string("DflyCondGraphRunner::build: ") + msg +
              (e != cudaSuccess ? (std::string(" (") + cudaGetErrorString(e) + ")") : "");
        delete st;
        return false;
    };

    cudaError_t e = cudaStreamCreateWithFlags(&st->run_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("create run_stream", e);
    e = cudaStreamCreateWithFlags(&st->body_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("create body_stream", e);
    e = cudaStreamCreateWithFlags(&st->if_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("create if_stream", e);

    if ((e = cudaMalloc(&st->d_state, sizeof(DevLoopState))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_plan, sizeof(DevTreePlan))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_verdict, sizeof(DevTreeVerdict))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_prop.tok1, kMaxDraftK * sizeof(std::int32_t))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_prop.p1, kMaxDraftK * sizeof(float))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_prop.tok2, kMaxDraftK * sizeof(std::int32_t))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_prop.p2, kMaxDraftK * sizeof(float))) != cudaSuccess ||
        (e = cudaMalloc(&st->d_prop.target_argmax, kMaxTreeNodes * sizeof(std::int32_t))) != cudaSuccess) {
        return fail("cudaMalloc device loop buffers", e);
    }
    if (cfg.stochastic && cfg.vocab_size > 0) {
        e = cudaMalloc(&st->d_prop.target_probs,
                       static_cast<std::size_t>(kMaxTreeNodes) * static_cast<std::size_t>(cfg.vocab_size) * sizeof(float));
        if (e != cudaSuccess) return fail("cudaMalloc target_probs", e);
    }
    if (!stop_tokens.empty()) {
        st->n_stops = static_cast<int>(stop_tokens.size());
        e = cudaMalloc(&st->d_stops, stop_tokens.size() * sizeof(std::int32_t));
        if (e != cudaSuccess) return fail("cudaMalloc stops", e);
        e = cudaMemcpy(st->d_stops, stop_tokens.data(), stop_tokens.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return fail("upload stops", e);
    }
    if ((e = cudaHostAlloc(&st->h_out, sizeof(CondLoopOutput), cudaHostAllocMapped)) != cudaSuccess ||
        (e = cudaHostGetDevicePointer(&st->d_out, st->h_out, 0)) != cudaSuccess ||
        (e = cudaHostAlloc(&st->h_continue, sizeof(std::int32_t), cudaHostAllocMapped)) != cudaSuccess ||
        (e = cudaHostGetDevicePointer(&st->d_continue, st->h_continue, 0)) != cudaSuccess) {
        return fail("cudaHostAlloc mapped output", e);
    }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if (!cfg.force_cuda12_fallback) {
        e = cudaGraphCreate(&st->root_graph, 0);
        if (e != cudaSuccess) return fail("cudaGraphCreate", e);

        cudaGraphConditionalHandle repeat_handle{};
        e = cudaGraphConditionalHandleCreate(&repeat_handle, st->root_graph, 1, cudaGraphCondAssignDefault);
        if (e != cudaSuccess) return fail("cudaGraphConditionalHandleCreate(while)", e);

        cudaGraphNodeParams outer{};
        outer.type = cudaGraphNodeTypeConditional;
        outer.conditional.handle = repeat_handle;
        outer.conditional.type = cudaGraphCondTypeWhile;
        outer.conditional.size = 1;
        cudaGraphNode_t while_node = nullptr;
        e = cudaGraphAddNode(&while_node, st->root_graph, nullptr, nullptr, 0, &outer);
        if (e != cudaSuccess) return fail("cudaGraphAddNode(while)", e);

        cudaGraph_t body_graph = outer.conditional.phGraph_out[0];
        e = cudaStreamBeginCaptureToGraph(st->body_stream, body_graph, nullptr, nullptr, 0,
                                          cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return fail("cudaStreamBeginCaptureToGraph(body)", e);

        // 1. Capture DFly2.1 draft proposal subgraph directly inside WHILE body.
        st->cap_propose(st->body_stream, st->d_state, st->d_plan, st->d_prop);

        // 2. Build linear or 2-branch confidence fork tree on GPU.
        launch_build_tree_plan(st->d_state, st->d_prop.tok1, st->d_prop.p1,
                               st->d_prop.tok2, st->d_prop.p2,
                               cfg.draft_k, cfg.enable_two_branch_tree, cfg.fork_cfg,
                               st->d_plan, st->body_stream);

        // 3. Capture Target verify subgraph directly inside WHILE body.
        st->cap_verify(st->body_stream, st->d_state, st->d_plan, st->d_prop);

        // 4. Lossless TVD=0 tree verification on GPU.
        launch_verify_tree(st->d_state, st->d_plan,
                           st->d_prop.target_argmax, st->d_prop.target_probs,
                           cfg.vocab_size, cfg.stochastic,
                           st->d_stops, st->n_stops, st->d_verdict, st->body_stream);

        // 5. Nested CUDA 13 IF conditional node: compact KV rows ONLY when secondary branch was accepted!
        if (st->d_kv_buf != nullptr && cfg.kv_dim > 0) {
            cudaGraphConditionalHandle compact_handle{};
            e = cudaGraphConditionalHandleCreate(&compact_handle, body_graph, 0, 0);
            if (e != cudaSuccess) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(st->body_stream, &dummy);
                return fail("cudaGraphConditionalHandleCreate(if)", e);
            }
            k_cond_set_compact_if<<<1, 32, 0, st->body_stream>>>(st->d_verdict, compact_handle);

            cudaStreamCaptureStatus cap_st{};
            const cudaGraphNode_t* deps = nullptr;
            const cudaGraphEdgeData* edges = nullptr;
            std::size_t n_deps = 0;
            e = cudaStreamGetCaptureInfo(st->body_stream, &cap_st, nullptr, nullptr, &deps, &edges, &n_deps);
            if (e != cudaSuccess) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(st->body_stream, &dummy);
                return fail("cudaStreamGetCaptureInfo(if)", e);
            }
            cudaGraphNodeParams if_p{};
            if_p.type = cudaGraphNodeTypeConditional;
            if_p.conditional.handle = compact_handle;
            if_p.conditional.type = cudaGraphCondTypeIf;
            if_p.conditional.size = 1;
            cudaGraphNode_t if_node = nullptr;
            e = cudaGraphAddNode(&if_node, body_graph, deps, edges, n_deps, &if_p);
            if (e != cudaSuccess) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(st->body_stream, &dummy);
                return fail("cudaGraphAddNode(if)", e);
            }
            e = cudaStreamBeginCaptureToGraph(st->if_stream, if_p.conditional.phGraph_out[0],
                                              nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
            if (e != cudaSuccess) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(st->body_stream, &dummy);
                return fail("cudaStreamBeginCaptureToGraph(if)", e);
            }
            launch_compact_kv_rows(st->d_kv_buf, cfg.kv_dim, st->d_verdict, 0, st->d_state, st->if_stream);
            cudaGraph_t if_captured = nullptr;
            e = cudaStreamEndCapture(st->if_stream, &if_captured);
            if (e != cudaSuccess) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(st->body_stream, &dummy);
                return fail("cudaStreamEndCapture(if)", e);
            }
            e = cudaStreamUpdateCaptureDependencies(st->body_stream, &if_node, nullptr, 1,
                                                    cudaStreamSetCaptureDependencies);
            if (e != cudaSuccess) {
                cudaGraph_t dummy = nullptr;
                cudaStreamEndCapture(st->body_stream, &dummy);
                return fail("cudaStreamUpdateCaptureDependencies(if)", e);
            }
        }

        // 6. Publish emitted tokens, advance state, and flip WHILE conditional handle on GPU!
        k_cond_commit_step_cuda13<<<1, 32, 0, st->body_stream>>>(
            st->d_state, st->d_plan, st->d_verdict, st->d_out, cfg.max_rounds, repeat_handle);

        cudaGraph_t captured = nullptr;
        e = cudaStreamEndCapture(st->body_stream, &captured);
        if (e != cudaSuccess) return fail("cudaStreamEndCapture(body)", e);

        e = cudaGraphInstantiate(&st->exec, st->root_graph, nullptr, nullptr, 0);
        if (e != cudaSuccess) return fail("cudaGraphInstantiate", e);
        st->use_cuda13 = true;
    }
#endif

    impl_ = st;
    return true;
}

bool DflyCondGraphRunner::run(std::int32_t base_pos, std::int32_t max_pos, std::int32_t anchor_tok,
                              std::int32_t remaining, std::uint64_t seed,
                              const std::function<void(std::int32_t)>& emit,
                              DevLoopState& out_state, std::string& err) {
    if (!impl_) { err = "DflyCondGraphRunner::run: not built"; return false; }
    auto& st = *impl_;

    DevLoopState init{};
    init.base_pos   = base_pos;
    init.max_pos    = max_pos;
    init.remaining  = remaining;
    init.anchor_tok = anchor_tok;
    init.rng_state  = (seed != 0) ? seed : 0x9E3779B97F4A7C15ULL;

    new (st.h_out) CondLoopOutput{};
    cudaError_t e = cudaMemcpyAsync(st.d_state, &init, sizeof(init), cudaMemcpyHostToDevice, st.run_stream);
    if (e != cudaSuccess) { err = cudaGetErrorString(e); return false; }

    if (st.use_cuda13) {
        // SINGLE CUDA 13 Conditional Graph Launch: ZERO host round-trips per accepted chain!
        e = cudaGraphLaunch(st.exec, st.run_stream);
        if (e != cudaSuccess) { err = cudaGetErrorString(e); return false; }

        std::uint32_t emitted = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            const std::uint32_t avail = st.h_out->count;
            std::atomic_thread_fence(std::memory_order_acquire);
            while (emitted < avail && emitted < static_cast<std::uint32_t>(kMaxOutputTok)) {
                if (emit) emit(st.h_out->tokens[emitted]);
                ++emitted;
            }
            const cudaError_t q = cudaStreamQuery(st.run_stream);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) { err = cudaGetErrorString(q); return false; }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) {
                st.h_out->cancel = 1u;
                err = "DflyCondGraphRunner::run: timeout waiting on CUDA 13 conditional graph";
                return false;
            }
            std::this_thread::yield();
        }
        const std::uint32_t final_cnt = st.h_out->count;
        std::atomic_thread_fence(std::memory_order_acquire);
        while (emitted < final_cnt && emitted < static_cast<std::uint32_t>(kMaxOutputTok)) {
            if (emit) emit(st.h_out->tokens[emitted]);
            ++emitted;
        }
        e = cudaMemcpy(&out_state, st.d_state, sizeof(out_state), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { err = cudaGetErrorString(e); return false; }

        g_cond_launches.fetch_add(1, std::memory_order_relaxed);
        g_cond_rounds.fetch_add(static_cast<std::uint64_t>(out_state.rounds), std::memory_order_relaxed);
        g_cond_tokens.fetch_add(static_cast<std::uint64_t>(out_state.produced), std::memory_order_relaxed);
        g_tree_rounds.fetch_add(static_cast<std::uint64_t>(out_state.tree_rounds), std::memory_order_relaxed);
        g_sec_accepts.fetch_add(static_cast<std::uint64_t>(out_state.secondary_hits), std::memory_order_relaxed);
        if (out_state.rounds > 1) {
            g_host_syncs_saved.fetch_add(static_cast<std::uint64_t>(out_state.rounds - 1), std::memory_order_relaxed);
        }
        return true;
    }

    // Clean CUDA 12.x compiled fallback using the exact same device kernels for 0-bit-diff parity!
    std::uint32_t emitted = 0;
    *st.h_continue = 1;
    while (*st.h_continue != 0) {
        st.cap_propose(st.run_stream, st.d_state, st.d_plan, st.d_prop);
        launch_build_tree_plan(st.d_state, st.d_prop.tok1, st.d_prop.p1,
                               st.d_prop.tok2, st.d_prop.p2,
                               st.cfg.draft_k, st.cfg.enable_two_branch_tree, st.cfg.fork_cfg,
                               st.d_plan, st.run_stream);
        st.cap_verify(st.run_stream, st.d_state, st.d_plan, st.d_prop);
        launch_verify_tree(st.d_state, st.d_plan,
                           st.d_prop.target_argmax, st.d_prop.target_probs,
                           st.cfg.vocab_size, st.cfg.stochastic,
                           st.d_stops, st.n_stops, st.d_verdict, st.run_stream);
        if (st.d_kv_buf != nullptr && st.cfg.kv_dim > 0) {
            launch_compact_kv_rows(st.d_kv_buf, st.cfg.kv_dim, st.d_verdict, 0, st.d_state, st.run_stream);
        }
        k_cond_commit_step_fallback<<<1, 32, 0, st.run_stream>>>(
            st.d_state, st.d_plan, st.d_verdict, st.d_out, st.cfg.max_rounds, st.d_continue);
        e = cudaStreamSynchronize(st.run_stream);
        if (e != cudaSuccess) { err = cudaGetErrorString(e); return false; }

        const std::uint32_t avail = st.h_out->count;
        while (emitted < avail && emitted < static_cast<std::uint32_t>(kMaxOutputTok)) {
            if (emit) emit(st.h_out->tokens[emitted]);
            ++emitted;
        }
    }
    e = cudaMemcpy(&out_state, st.d_state, sizeof(out_state), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { err = cudaGetErrorString(e); return false; }

    g_fallback_launches.fetch_add(1, std::memory_order_relaxed);
    g_cond_rounds.fetch_add(static_cast<std::uint64_t>(out_state.rounds), std::memory_order_relaxed);
    g_cond_tokens.fetch_add(static_cast<std::uint64_t>(out_state.produced), std::memory_order_relaxed);
    g_tree_rounds.fetch_add(static_cast<std::uint64_t>(out_state.tree_rounds), std::memory_order_relaxed);
    g_sec_accepts.fetch_add(static_cast<std::uint64_t>(out_state.secondary_hits), std::memory_order_relaxed);
    return true;
}

DflyCondGraphStats stats() noexcept {
    DflyCondGraphStats s{};
    s.cond_graph_launches      = g_cond_launches.load(std::memory_order_relaxed);
    s.cond_graph_rounds        = g_cond_rounds.load(std::memory_order_relaxed);
    s.cond_graph_tokens        = g_cond_tokens.load(std::memory_order_relaxed);
    s.tree_fork_rounds         = g_tree_rounds.load(std::memory_order_relaxed);
    s.secondary_branch_accepts = g_sec_accepts.load(std::memory_order_relaxed);
    s.fallback_launches        = g_fallback_launches.load(std::memory_order_relaxed);
    s.host_syncs_saved         = g_host_syncs_saved.load(std::memory_order_relaxed);
    s.cuda13_if_captures       = g_cuda13_if_captures.load(std::memory_order_relaxed);
    s.gpu_greedy_verify_rounds = g_gpu_greedy_verify_rounds.load(std::memory_order_relaxed);
    s.d2h_logits_bytes_saved   = g_d2h_logits_bytes_saved.load(std::memory_order_relaxed);
    return s;
}

void reset_stats() noexcept {
    g_cond_launches.store(0, std::memory_order_relaxed);
    g_cond_rounds.store(0, std::memory_order_relaxed);
    g_cond_tokens.store(0, std::memory_order_relaxed);
    g_tree_rounds.store(0, std::memory_order_relaxed);
    g_sec_accepts.store(0, std::memory_order_relaxed);
    g_fallback_launches.store(0, std::memory_order_relaxed);
    g_host_syncs_saved.store(0, std::memory_order_relaxed);
    g_cuda13_if_captures.store(0, std::memory_order_relaxed);
    g_gpu_greedy_verify_rounds.store(0, std::memory_order_relaxed);
    g_d2h_logits_bytes_saved.store(0, std::memory_order_relaxed);
}

void record_cuda13_if_capture(std::uint64_t delta) noexcept {
    g_cuda13_if_captures.fetch_add(delta, std::memory_order_relaxed);
}

void record_gpu_greedy_verify(std::uint64_t d2h_bytes_saved) noexcept {
    g_gpu_greedy_verify_rounds.fetch_add(1, std::memory_order_relaxed);
    g_d2h_logits_bytes_saved.fetch_add(d2h_bytes_saved, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::dfly_cond
