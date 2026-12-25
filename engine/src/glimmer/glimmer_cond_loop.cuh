#pragma once
// engine/src/glimmer/glimmer_cond_loop.cuh
// Clean-room MIT CUDA 13 Conditional Graph Speculative Loop for Muse-Glimmer DFlash-2 (M = 16).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Runs multi-round greedy (no-penalty), single-GPU, zero-CPU-FFN, GPU-selector DFlash-2
// speculative decoding inside a single CUDA 13 `cudaGraphCondTypeWhile` graph with ZERO
// host synchronization between rounds, while streaming emitted tokens live to host via
// system-fenced pinned-mapped memory and supporting clean cancellation & elastic-KV exit.
//
// Ring-buffer invariant required when wiring `graph_tap_ingest_raw` (fixed T = 16):
//   When `draft_sw_win > 0` and `draft_kv_ring_cap > 0` and `draft_kv_ring_cap < max_ctx`,
//   the caller MUST allocate `draft_kv_ring_cap >= draft_sw_win + 32` (e.g. 2080 for dsw=2048).
//   Because Child Graph 3 writes all 16 tap rows at `[old_df_pos, old_df_pos + 15]` while
//   `df_pos` advances by `count in [1..16]`, the `16 - count` speculative slots lie strictly in
//   the future `[old_df_pos + count, old_df_pos + 15]`, leaving `[old_df_pos + count - dsw, old_df_pos + count)`
//   100% intact, and the next round's Draft Propose cleanly overwrites `[old_df_pos + count, old_df_pos + count + 16)`.

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace strata::glimmer::condloop {

inline constexpr int kBlockSize = 16;
inline constexpr int kDraftOffer = 15;
inline constexpr int kMinDraftRingHeadroom = 32; // >= 2 * kBlockSize
inline constexpr int32_t kDefaultOutputCapacity = 16384;

inline constexpr bool available() noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    return true;
#else
    return false;
#endif
}

// CUDA Graph Conditional Nodes and system-scope atomics require Volta (sm_70) or newer (#11022).
inline bool device_supported(int device) noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return major >= 7;
#else
    (void)device;
    return false;
#endif
}

// Verifies the draft KV ring invariant needed for fixed-T=16 Child Graph 3 tap ingest.
inline bool draft_ring_cap_valid(int draft_kv_ring_cap, int draft_sw_win, int max_ctx) noexcept {
    if (draft_sw_win <= 0 || draft_kv_ring_cap <= 0 || draft_kv_ring_cap >= max_ctx) {
        return true;
    }
    return draft_kv_ring_cap >= draft_sw_win + kMinDraftRingHeadroom;
}

// Compact device-side speculative metrics accumulated inside CondLoop/TreeCondLoop with
// ZERO extra host-device syncs (read back once in CondLoopState at burst end; zero cost when enabled == 0).
struct CondLoopMetrics {
    uint32_t enabled = 0;
    uint32_t linear_rounds = 0;
    uint32_t tree_rounds = 0;
    uint32_t linear_accepted = 0;
    uint32_t tree_accepted = 0;
    uint32_t streak_counts[17] = {};      // exact accepted draft count [0..15], [16] = 16+
    uint32_t reject_depth_hist[17] = {};  // depth of first rejection [0..15], [16] = 16+
    uint32_t max_streak = 0;
    uint32_t sum_tree_nodes = 0;
    uint32_t sum_tree_depth = 0;
    uint32_t sum_branch_children = 0;
    uint32_t sum_internal_nodes = 0;
    uint32_t max_branch_width = 0;
    uint32_t primary_spine_accepted = 0;
    uint32_t fork_branch_accepted = 0;
    uint32_t fork_rescue_rounds = 0;
    uint32_t fork_rescue_bonus_tokens = 0;
    float sum_top1_prob_acc = 0.0f;
    float sum_top1_prob_rej = 0.0f;
    uint32_t cnt_top1_prob_acc = 0;
    uint32_t cnt_top1_prob_rej = 0;
};

// Persistent device-side state updated once per speculative round inside the CUDA 13 While loop.
struct alignas(64) CondLoopState {
    int32_t pos = 0;                 // current target KV write position
    int32_t df_pos = 0;              // current draft KV write position
    int32_t anchor_id = 0;           // current anchor token ID (fed to draft & target row 0)
    int32_t remaining = 0;           // tokens still remaining to generate
    int32_t produced = 0;            // tokens emitted during this run() invocation
    int32_t rounds = 0;              // speculative rounds completed during this run()
    int32_t accepted_total = 0;      // retained draft tokens accepted across rounds
    int32_t offered_total = 0;       // draft offers counted across rounds (clamped by remaining)
    int32_t stopped = 0;             // 1 if EOS or EOT was emitted
    int32_t eos_id = -1;             // EOS token ID (< 0 disables)
    int32_t eot_id = -1;             // EOT token ID (< 0 disables)
    int32_t max_ctx = 0;             // hard sequence context limit
    int32_t kv_mapped_limit = 0;     // elastic KV mapped ceiling (loop exits cleanly before exceeding)
    int32_t sw_win = 0;              // draft sliding window size (informational / diagnostics)
    int32_t min_remaining_round = 2; // stop loop when remaining < this (lets host run T=1 tail)
    int32_t max_rounds = 0;          // optional per-run round cap (> 0 enables burst mode alongside SuffixDrafter)
    int32_t max_output_tokens = 0;   // capacity of out_tokens buffer
    int32_t* out_tokens = nullptr;   // device-mapped pointer to pinned token output array
    int32_t ema_acc_q8 = 4 * 256;    // Q8 fixed-point EMA of accepted drafts for adaptive tree chain floor
    int32_t prev_acc = 0;            // last round's accepted draft count
    int32_t tree_fork_wins = 0;      // diagnostic count of non-linear tree wins inside this run()
    CondLoopMetrics metrics{};       // opt-in device-side speculative telemetry (GLIMMER_SPEC_STATS=1)
};

// Host-GPU shared control block allocated in pinned mapped memory.
struct alignas(64) CondLoopControl {
    volatile uint32_t count = 0u;  // monotonic count of published tokens visible in out_tokens[0..count-1]
    volatile uint32_t cancel = 0u; // set to 1 by host to request early loop exit after current round
};

// Device buffer bindings and pre-captured child graphs for CondLoopRunner::build().
struct CondLoopBindings {
    int device = 0;

    // Workspace device pointers read/written by the child graphs:
    int32_t* d_pos = nullptr;             // [1] target/draft/tap position scalar
    int32_t* d_tap_pos = nullptr;         // [1] optional separate tap position scalar (defaults to d_pos if null)
    int32_t* d_df_kv_len = nullptr;       // [1] draft KV length (set to df_pos + 16)
    int32_t* d_anchor_id = nullptr;       // [1] draft anchor token ID (for GPU embed gather + selector chain)
    const int32_t* d_df_ids = nullptr;    // [16] draft proposed token IDs produced by graph_draft_raw
    int32_t* d_tok_ids = nullptr;         // [16] target verify input token IDs consumed by graph_verify_raw
    const int32_t* d_argmax_ids = nullptr;// [16] target greedy argmax output IDs produced by graph_verify_raw

    // Draft KV ring geometry (validated against draft_ring_cap_valid when graph_tap_ingest_raw != nullptr).
    int draft_kv_ring_cap = 0;
    int draft_sw_win = 0;
    int max_ctx = 0;

    // Pre-captured raw CUDA graphs (cloned into the conditional While body by cudaGraphAddChildGraphNode):
    //   1. Draft Propose: GPU embed gather of d_anchor_id[0] + mask rows + 5 draft layers +
    //      LM head topk16 + df_sel_hidden + k_dflash_selector_chain15 -> d_df_ids[0..15]
    cudaGraph_t graph_draft_raw = nullptr;
    //   2. Target Verify (T=16, capture_taps=true, AllGreedyArgmax): GPU embed gather of d_tok_ids[0..15] +
    //      52 target layers + 5 tap captures -> d_argmax_ids[0..15]
    cudaGraph_t graph_verify_raw = nullptr;
    //   3. Draft Tap Ingest (fixed T=16, optional): df_fc + df_hidden_norm + 5x (wk, wv, k_qk_norm_rope_kv)
    //      using *d_tap_pos = old_df_pos
    cudaGraph_t graph_tap_ingest_raw = nullptr;
};

// Device buffer bindings for CondLoopRunner::build_from_capture() (direct CUDA 13 capture into While body).
struct CondLoopCaptureBindings {
    int device = 0;
    int32_t* d_pos = nullptr;             // [1] target/draft/tap position scalar
    int32_t* d_tap_pos = nullptr;         // [1] optional separate tap position scalar (defaults to d_pos if null)
    int32_t* d_df_kv_len = nullptr;       // [1] draft KV length (set to df_pos + 16)
    int32_t* d_anchor_id = nullptr;       // [1] draft anchor token ID (for GPU embed gather + selector chain)
    const int32_t* d_df_ids = nullptr;    // [16] draft proposed token IDs
    int32_t* d_tok_ids = nullptr;         // [16] target verify input token IDs
    const int32_t* d_argmax_ids = nullptr;// [16] target greedy argmax output IDs
    int draft_kv_ring_cap = 0;
    int draft_sw_win = 0;
    int max_ctx = 0;
};

// Device buffer bindings for CondLoopRunner::build_tree_from_capture() (zero-sync greedy tree-16 While loop).
struct CondLoopTreeCaptureBindings : CondLoopCaptureBindings {
    const int32_t* d_tree_parent = nullptr;    // [16] tree parent indices produced by k_dflash_selector_tree
    const int32_t* d_tree_depth = nullptr;     // [16] optional node depths (for GLIMMER_SPEC_STATS=1)
    const int32_t* d_tree_n_nodes = nullptr;   // [1] active tree node count produced by k_dflash_selector_tree
    const float* d_tree_top1_prob = nullptr;   // [16] optional per-node top-1 prob (for GLIMMER_SPEC_STATS=1)
    int32_t* d_tree_win_slots = nullptr;       // [16] winning slot path written for k_compact_tree_kv/taps
    int32_t* d_tree_keep = nullptr;            // [1] compaction count (0 when linear -> instant no-op)
    int32_t* d_tree_chain_floor = nullptr;     // [1] adaptive primary chain floor fed into k_dflash_selector_tree
};

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)

namespace detail {

inline uint32_t host_load_acquire(const volatile uint32_t* p) noexcept {
    const uint32_t v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

inline void host_store_release(volatile uint32_t* p, uint32_t v) noexcept {
    std::atomic_thread_fence(std::memory_order_release);
    *p = v;
}

__device__ __forceinline__ void dev_store_release_sys(volatile uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    atomicExch_system(const_cast<uint32_t*>(p), v);
#else
    __threadfence_system();
    *p = v;
#endif
}

__device__ __forceinline__ uint32_t dev_load_acquire_sys(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return atomicAdd_system(const_cast<uint32_t*>(p), 0u);
#else
    __threadfence_system();
    return *p;
#endif
}

// Node 0: Prepare device scalars for Draft Propose child graph.
// 0 register spills across SM70..SM121.
__global__ void __launch_bounds__(32) k_cond_draft_prep(
    const CondLoopState* __restrict__ state,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_df_kv_len,
    int32_t* __restrict__ d_anchor_id) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t dp = state->df_pos;
        *d_pos = dp;
        *d_df_kv_len = dp + kBlockSize;
        *d_anchor_id = state->anchor_id;
    }
}

// Node 2: Copy proposed draft token IDs into target verify input buffer and set target KV position.
// 0 register spills across SM70..SM121.
__global__ void __launch_bounds__(32) k_cond_verify_prep(
    const CondLoopState* __restrict__ state,
    const int32_t* __restrict__ d_df_ids,
    int32_t* __restrict__ d_tok_ids,
    int32_t* __restrict__ d_pos) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane < kBlockSize) {
        d_tok_ids[lane] = d_df_ids[lane];
    }
    if (lane == 0) {
        *d_pos = state->pos;
    }
}

// Node 4: Warp-parallel greedy DFlash-2 verification, token publication, state advance,
// tap-ingest position setup, and CUDA 13 While-loop repeat handle update.
// Grid: (1), Block: (32). 0 register spills across SM70..SM121.
__global__ void __launch_bounds__(32) k_cond_verify_and_publish(
    CondLoopState* __restrict__ state,
    const int32_t* __restrict__ d_df_ids,
    const int32_t* __restrict__ d_argmax_ids,
    int32_t* __restrict__ d_tap_pos,
    CondLoopControl* __restrict__ out_ctrl,
    cudaGraphConditionalHandle repeat_handle) {
    const int lane = static_cast<int>(threadIdx.x);
    const int32_t arg_i = (lane < kBlockSize) ? d_argmax_ids[lane] : 0;
    const int32_t dft_next = (lane < kDraftOffer) ? d_df_ids[lane + 1] : -1;
    const uint32_t mismatch_mask = __ballot_sync(0xFFFFFFFFu, (lane < kDraftOffer) && (arg_i != dft_next));
    const int32_t acc = (mismatch_mask == 0u) ? kDraftOffer : (__ffs(static_cast<int>(mismatch_mask)) - 1);

    if (lane == 0) {
        const int32_t old_pos = state->pos;
        const int32_t old_df_pos = state->df_pos;
        const int32_t rem = state->remaining;
        const int32_t prod = state->produced;
        const int32_t max_out = state->max_output_tokens;
        const int32_t commit_n = acc + 1; // 1..16
        const int32_t room = (max_out > prod) ? (max_out - prod) : 0;
        int32_t limit = commit_n;
        if (rem < limit) limit = rem;
        if (room < limit) limit = room;
        if (limit < 0) limit = 0;

        int32_t* __restrict__ out_toks = state->out_tokens;
        const int32_t eos_id = state->eos_id;
        const int32_t eot_id = state->eot_id;

        int32_t emitted = 0;
        int32_t last_tok = state->anchor_id;
        int32_t hit_stop = 0;
        for (int32_t i = 0; i < limit; ++i) {
            const int32_t tok = d_argmax_ids[i];
            out_toks[prod + i] = tok;
            last_tok = tok;
            ++emitted;
            if ((eos_id >= 0 && tok == eos_id) || (eot_id >= 0 && tok == eot_id)) {
                hit_stop = 1;
                break;
            }
        }

        const int32_t offer_cap = (rem > kDraftOffer) ? kDraftOffer : ((rem > 0) ? rem : 0);
        const int32_t retained_acc = (acc < emitted) ? acc : emitted;

        // Point Child Graph 3 (fixed T=16 Draft Tap Ingest) at old_df_pos BEFORE advancing df_pos.
        *d_tap_pos = old_df_pos;

        const int32_t next_pos = old_pos + emitted;
        const int32_t next_prod = prod + emitted;
        const int32_t next_rem = rem - emitted;

        state->pos = next_pos;
        state->df_pos = old_df_pos + emitted;
        state->anchor_id = last_tok;
        state->produced = next_prod;
        state->remaining = next_rem;
        state->rounds += 1;
        state->accepted_total += retained_acc;
        state->offered_total += offer_cap;
        if (hit_stop) state->stopped = 1;
        if (state->metrics.enabled != 0u) {
            const uint32_t a = static_cast<uint32_t>((acc < 0) ? 0 : ((acc > kDraftOffer) ? kDraftOffer : acc));
            state->metrics.linear_rounds += 1u;
            state->metrics.linear_accepted += a;
            state->metrics.streak_counts[a] += 1u;
            if (a > state->metrics.max_streak) state->metrics.max_streak = a;
            state->metrics.sum_tree_nodes += static_cast<uint32_t>(kBlockSize);
            state->metrics.sum_tree_depth += static_cast<uint32_t>(kDraftOffer);
            state->metrics.sum_branch_children += static_cast<uint32_t>(kDraftOffer);
            state->metrics.sum_internal_nodes += static_cast<uint32_t>(kDraftOffer);
            if (state->metrics.max_branch_width < 1u) state->metrics.max_branch_width = 1u;
            state->metrics.primary_spine_accepted += a;
            if (a < static_cast<uint32_t>(kDraftOffer)) {
                state->metrics.reject_depth_hist[a] += 1u;
            }
        }

        // Flush emitted token writes to system memory before publishing updated count to host.
        __threadfence_system();
        dev_store_release_sys(&out_ctrl->count, static_cast<uint32_t>(next_prod));

        const uint32_t cancelled = dev_load_acquire_sys(&out_ctrl->cancel);
        const int32_t pos_limit = (state->kv_mapped_limit > 0 && state->kv_mapped_limit < state->max_ctx)
                                      ? state->kv_mapped_limit
                                      : state->max_ctx;
        const int32_t min_rem = (state->min_remaining_round > 1) ? state->min_remaining_round : 1;
        const bool rounds_ok = (state->max_rounds <= 0) || (state->rounds < state->max_rounds);
        const bool keep_going =
            (emitted > 0) &&
            (state->stopped == 0) &&
            (cancelled == 0u) &&
            rounds_ok &&
            (next_rem >= min_rem) &&
            (next_prod < max_out) &&
            (next_pos + kBlockSize <= pos_limit);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        cudaGraphSetConditional(repeat_handle, keep_going ? 1u : 0u);
#else
        (void)repeat_handle;
        (void)keep_going;
#endif
    }
}

__device__ __forceinline__ int32_t dev_chain_floor(int32_t ema_acc_q8, int32_t prev_acc) {
    const int32_t max_d = kBlockSize - 1;
    if (ema_acc_q8 >= 9 * 256 || prev_acc >= 11) return max_d;
    const int32_t ema_ceil = ((ema_acc_q8 > 0 ? ema_acc_q8 : 0) + 255) >> 8;
    int32_t d = ema_ceil + 3;
    if (d < 5) d = 5;
    if (d > max_d) d = max_d;
    return d;
}

// Tree Node 0: Prepare device scalars + adaptive chain floor for Tree Draft Propose child graph.
// 0 register spills across SM70..SM121.
__global__ void __launch_bounds__(32) k_cond_tree_draft_prep(
    const CondLoopState* __restrict__ state,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_df_kv_len,
    int32_t* __restrict__ d_anchor_id,
    int32_t* __restrict__ d_tree_chain_floor) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t dp = state->df_pos;
        *d_pos = dp;
        *d_df_kv_len = dp + kBlockSize;
        *d_anchor_id = state->anchor_id;
        if (d_tree_chain_floor) {
            *d_tree_chain_floor = dev_chain_floor(state->ema_acc_q8, state->prev_acc);
        }
    }
}

// Tree Node 4: Single-warp greedy verify-tree walk, winning-slot compaction setup,
// live token publication, adaptive EMA update, and CUDA conditional While handle update.
// Grid: (1), Block: (32). 0 register spills across SM70..SM121.
__global__ void __launch_bounds__(32) k_cond_tree_verify_and_publish(
    CondLoopState* __restrict__ state,
    const int32_t* __restrict__ d_df_ids,
    const int32_t* __restrict__ d_tree_parent,
    const int32_t* __restrict__ d_tree_depth,
    const int32_t* __restrict__ d_tree_n_nodes,
    const float* __restrict__ d_tree_top1_prob,
    const int32_t* __restrict__ d_argmax_ids,
    int32_t* __restrict__ d_tree_win_slots,
    int32_t* __restrict__ d_tree_keep,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_tap_pos,
    CondLoopControl* __restrict__ out_ctrl,
    cudaGraphConditionalHandle repeat_handle) {
    const int lane = static_cast<int>(threadIdx.x);
    const int32_t my_tok = (lane < kBlockSize) ? d_df_ids[lane] : -1;
    const int32_t my_par = (lane < kBlockSize) ? d_tree_parent[lane] : -1;
    const int32_t my_arg = (lane < kBlockSize) ? d_argmax_ids[lane] : 0;
    int32_t n_nodes = d_tree_n_nodes ? *d_tree_n_nodes : kBlockSize;
    if (n_nodes < 1) n_nodes = 1;
    if (n_nodes > kBlockSize) n_nodes = kBlockSize;

    __shared__ int32_t s_win_slots[kBlockSize];
    __shared__ int32_t s_win_toks[kBlockSize];
    __shared__ uint8_t s_child_cnt[kBlockSize];
    __shared__ int8_t  s_first_child[kBlockSize];
    int32_t commit_n = 0;
    int32_t cur = 0;

    // Walk up to kBlockSize steps using warp-parallel child lookup (128 B shared, 0 stack/local).
    for (int step = 0; step < kBlockSize; ++step) {
        const int32_t y = __shfl_sync(0xFFFFFFFFu, my_arg, cur);
        if (lane == 0) {
            s_win_slots[commit_n] = cur;
            s_win_toks[commit_n] = y;
        }
        ++commit_n;
        const bool is_child = (lane > cur && lane < n_nodes && my_par == cur && my_tok == y);
        const uint32_t cmask = __ballot_sync(0xFFFFFFFFu, is_child);
        if (cmask == 0u) break;
        const int32_t next_slot = __ffs(static_cast<int>(cmask)) - 1;
        cur = next_slot;
    }

    if (lane == 0) {
        const int32_t old_pos = state->pos;
        const int32_t old_df_pos = state->df_pos;
        const int32_t rem = state->remaining;
        const int32_t prod = state->produced;
        const int32_t max_out = state->max_output_tokens;
        const int32_t acc = (commit_n > 0) ? (commit_n - 1) : 0;
        const int32_t room = (max_out > prod) ? (max_out - prod) : 0;
        int32_t limit = commit_n;
        if (rem < limit) limit = rem;
        if (room < limit) limit = room;
        if (limit < 0) limit = 0;

        int32_t* __restrict__ out_toks = state->out_tokens;
        const int32_t eos_id = state->eos_id;
        const int32_t eot_id = state->eot_id;

        int32_t emitted = 0;
        int32_t last_tok = state->anchor_id;
        int32_t hit_stop = 0;
        bool prefix_linear = true;
        for (int32_t i = 0; i < limit; ++i) {
            const int32_t tok = s_win_toks[i];
            const int32_t slot = s_win_slots[i];
            if (slot != i) prefix_linear = false;
            d_tree_win_slots[i] = slot;
            out_toks[prod + i] = tok;
            last_tok = tok;
            ++emitted;
            if ((eos_id >= 0 && tok == eos_id) || (eot_id >= 0 && tok == eot_id)) {
                hit_stop = 1;
                break;
            }
        }
        // Setting *d_tree_keep = 0 when the committed prefix is already linear turns
        // k_compact_tree_kv and k_compact_tree_taps into instant 1-cycle no-ops.
        *d_tree_keep = (prefix_linear || emitted <= 1) ? 0 : emitted;
        if (!prefix_linear && emitted > 1) {
            state->tree_fork_wins += 1;
        }

        // Point k_compact_tree_kv (*d_pos) and Child Graph 3 tap ingest (*d_tap_pos) at old_pos/old_df_pos.
        *d_pos = old_pos;
        if (d_tap_pos && d_tap_pos != d_pos) {
            *d_tap_pos = old_df_pos;
        }

        const int32_t offer_cap = (rem > kDraftOffer) ? kDraftOffer : ((rem > 0) ? rem : 0);
        const int32_t retained_acc = (acc < emitted) ? acc : emitted;

        const int32_t next_pos = old_pos + emitted;
        const int32_t next_prod = prod + emitted;
        const int32_t next_rem = rem - emitted;

        state->pos = next_pos;
        state->df_pos = old_df_pos + emitted;
        state->anchor_id = last_tok;
        state->produced = next_prod;
        state->remaining = next_rem;
        state->rounds += 1;
        state->accepted_total += retained_acc;
        state->offered_total += offer_cap;
        const int32_t clamped_acc = (acc < 0) ? 0 : ((acc > kDraftOffer) ? kDraftOffer : acc);
        state->ema_acc_q8 = (3 * state->ema_acc_q8 + clamped_acc * 256 + 2) >> 2;
        state->prev_acc = clamped_acc;
        if (hit_stop) state->stopped = 1;

        if (state->metrics.enabled != 0u) {
            for (int i = 0; i < kBlockSize; ++i) {
                s_child_cnt[i] = 0u;
                s_first_child[i] = -1;
            }
            uint32_t max_d = 0u;
            for (int i = 1; i < n_nodes; ++i) {
                const int32_t p = d_tree_parent[i];
                if (p >= 0 && p < i) {
                    s_child_cnt[p] += 1u;
                    if (s_first_child[p] < 0) s_first_child[p] = static_cast<int8_t>(i);
                }
                if (d_tree_depth != nullptr) {
                    const uint32_t di = static_cast<uint32_t>(d_tree_depth[i] > 0 ? d_tree_depth[i] : 0);
                    if (di > max_d) max_d = di;
                }
            }
            if (d_tree_depth == nullptr) max_d = static_cast<uint32_t>(n_nodes > 0 ? n_nodes - 1 : 0);
            uint32_t max_bw = 0u, internal_n = 0u, total_ch = 0u;
            for (int u = 0; u < n_nodes; ++u) {
                const uint32_t c = s_child_cnt[u];
                if (c > 0u) {
                    ++internal_n;
                    total_ch += c;
                    if (c > max_bw) max_bw = c;
                }
            }
            const uint32_t a = static_cast<uint32_t>(clamped_acc);
            if (max_bw > 1u) {
                state->metrics.tree_rounds += 1u;
                state->metrics.tree_accepted += a;
            } else {
                state->metrics.linear_rounds += 1u;
                state->metrics.linear_accepted += a;
            }
            state->metrics.streak_counts[a] += 1u;
            if (a > state->metrics.max_streak) state->metrics.max_streak = a;
            state->metrics.sum_tree_nodes += static_cast<uint32_t>(n_nodes);
            state->metrics.sum_tree_depth += max_d;
            state->metrics.sum_branch_children += total_ch;
            state->metrics.sum_internal_nodes += internal_n;
            if (max_bw > state->metrics.max_branch_width) state->metrics.max_branch_width = max_bw;

            bool forked = false;
            for (int32_t step = 1; step < commit_n; ++step) {
                const int32_t prev_u = s_win_slots[step - 1];
                const int32_t cur_v = s_win_slots[step];
                if (prev_u >= 0 && prev_u < n_nodes) {
                    if (!forked && static_cast<int32_t>(s_first_child[prev_u]) != cur_v) {
                        forked = true;
                        state->metrics.fork_rescue_rounds += 1u;
                    }
                    if (d_tree_top1_prob != nullptr) {
                        const float tp = d_tree_top1_prob[prev_u];
                        if (tp > 0.0f) {
                            state->metrics.sum_top1_prob_acc += tp;
                            state->metrics.cnt_top1_prob_acc += 1u;
                        }
                    }
                }
                if (!forked) {
                    state->metrics.primary_spine_accepted += 1u;
                } else {
                    state->metrics.fork_branch_accepted += 1u;
                    state->metrics.fork_rescue_bonus_tokens += 1u;
                }
            }
            if (commit_n > 0) {
                const int32_t term_u = s_win_slots[commit_n - 1];
                if (term_u >= 0 && term_u < n_nodes && s_child_cnt[term_u] > 0u) {
                    state->metrics.reject_depth_hist[a] += 1u;
                    if (d_tree_top1_prob != nullptr) {
                        const float tp = d_tree_top1_prob[term_u];
                        if (tp > 0.0f) {
                            state->metrics.sum_top1_prob_rej += tp;
                            state->metrics.cnt_top1_prob_rej += 1u;
                        }
                    }
                }
            }
        }

        __threadfence_system();
        dev_store_release_sys(&out_ctrl->count, static_cast<uint32_t>(next_prod));

        const uint32_t cancelled = dev_load_acquire_sys(&out_ctrl->cancel);
        const int32_t pos_limit = (state->kv_mapped_limit > 0 && state->kv_mapped_limit < state->max_ctx)
                                      ? state->kv_mapped_limit
                                      : state->max_ctx;
        const int32_t min_rem = (state->min_remaining_round > 1) ? state->min_remaining_round : 1;
        // When SuffixDrafter is active (max_rounds > 0) and a high-copy streak just appeared (acc >= 12),
        // yield back to host immediately so SuffixDrafter can lock onto wide-32/wide-64 copy drafts.
        const bool suffix_yield = (state->max_rounds > 0) && (clamped_acc >= 12);
        const bool rounds_ok = (state->max_rounds <= 0) || (state->rounds < state->max_rounds);
        const bool keep_going =
            (emitted > 0) &&
            (state->stopped == 0) &&
            (cancelled == 0u) &&
            !suffix_yield &&
            rounds_ok &&
            (next_rem >= min_rem) &&
            (next_prod < max_out) &&
            (next_pos + kBlockSize <= pos_limit);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        cudaGraphSetConditional(repeat_handle, keep_going ? 1u : 0u);
#else
        (void)repeat_handle;
        (void)keep_going;
#endif
    }
}

} // namespace detail

class CondLoopRunner {
public:
    CondLoopRunner() = default;
    ~CondLoopRunner() { reset(); }
    CondLoopRunner(const CondLoopRunner&) = delete;
    CondLoopRunner& operator=(const CondLoopRunner&) = delete;

    bool ready() const noexcept { return ready_; }
    int32_t output_capacity() const noexcept { return out_tok_cap_; }

    void reset() {
        if (h_ctrl_) {
            detail::host_store_release(&h_ctrl_->cancel, 1u);
        }
        if (dev_ >= 0) {
            int prev = 0;
            const bool switched = (cudaGetDevice(&prev) == cudaSuccess && prev != dev_);
            if (switched) (void)cudaSetDevice(dev_);
            if (done_ev_) {
                (void)cudaEventDestroy(done_ev_);
                done_ev_ = nullptr;
            }
            if (exec_) {
                (void)cudaGraphExecDestroy(exec_);
                exec_ = nullptr;
            }
            if (graph_) {
                (void)cudaGraphDestroy(graph_);
                graph_ = nullptr;
            }
            if (d_state_) {
                (void)cudaFree(d_state_);
                d_state_ = nullptr;
            }
            if (h_ctrl_) {
                (void)cudaFreeHost(h_ctrl_);
                h_ctrl_ = nullptr;
                d_ctrl_ = nullptr;
            }
            if (h_tokens_) {
                (void)cudaFreeHost(h_tokens_);
                h_tokens_ = nullptr;
                d_tokens_ = nullptr;
            }
            if (switched) (void)cudaSetDevice(prev);
        }
        dev_ = -1;
        out_tok_cap_ = 0;
        ready_ = false;
    }

    // Builds and instantiates the reusable CUDA 13 conditional While graph from pre-captured
    // draft, target-verify, and tap-ingest child graphs.
    bool build(const CondLoopBindings& b, std::string* err_out = nullptr,
               int32_t initial_output_capacity = kDefaultOutputCapacity) {
        reset();
        auto fail = [&](const std::string& msg, cudaError_t err = cudaSuccess) -> bool {
            if (err_out) {
                if (err != cudaSuccess) {
                    *err_out = msg + ": " + cudaGetErrorString(err);
                } else {
                    *err_out = msg;
                }
            }
            (void)cudaGetLastError();
            reset();
            return false;
        };

        if (!b.d_pos || !b.d_df_kv_len || !b.d_anchor_id ||
            !b.d_df_ids || !b.d_tok_ids || !b.d_argmax_ids ||
            !b.graph_draft_raw || !b.graph_verify_raw) {
            return fail("CondLoopRunner::build: missing required device pointers or child graphs");
        }
        if (b.graph_tap_ingest_raw != nullptr &&
            !draft_ring_cap_valid(b.draft_kv_ring_cap, b.draft_sw_win, b.max_ctx)) {
            return fail("CondLoopRunner::build: draft_kv_ring_cap (" + std::to_string(b.draft_kv_ring_cap) +
                        ") must be >= draft_sw_win + 32 (" + std::to_string(b.draft_sw_win + kMinDraftRingHeadroom) +
                        ") for fixed T=16 tap ingest");
        }

        cudaError_t ce = cudaSetDevice(b.device);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaSetDevice failed", ce);
        }
        if (!device_supported(b.device)) {
            return fail("CondLoopRunner::build: requires compute capability >= 7.0 (Volta+)");
        }
        dev_ = b.device;

        const int32_t cap = (std::max)(initial_output_capacity, static_cast<int32_t>(kBlockSize));
        ce = cudaMalloc(&d_state_, sizeof(CondLoopState));
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaMalloc(CondLoopState) failed", ce);
        }
        ce = cudaHostAlloc(reinterpret_cast<void**>(&h_ctrl_), sizeof(CondLoopControl), cudaHostAllocMapped);
        if (ce == cudaSuccess) {
            ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctrl_), h_ctrl_, 0);
        }
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaHostAlloc(CondLoopControl) failed", ce);
        }
        h_ctrl_->count = 0u;
        h_ctrl_->cancel = 0u;

        if (!ensure_output_capacity_locked(cap)) {
            return fail("CondLoopRunner::build: cudaHostAlloc(out_tokens) failed", cudaGetLastError());
        }
        ce = cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaEventCreateWithFlags failed", ce);
        }

        ce = cudaGraphCreate(&graph_, 0);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphCreate failed", ce);
        }
        cudaGraphConditionalHandle repeat_handle = 0;
        ce = cudaGraphConditionalHandleCreate(&repeat_handle, graph_, 1u, cudaGraphCondAssignDefault);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphConditionalHandleCreate failed", ce);
        }

        cudaGraphNodeParams outer{};
        outer.type = cudaGraphNodeTypeConditional;
        outer.conditional.handle = repeat_handle;
        outer.conditional.type = cudaGraphCondTypeWhile;
        outer.conditional.size = 1u;
        cudaGraphNode_t while_node = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
        ce = cudaGraphAddNode(&while_node, graph_, nullptr, nullptr, 0u, &outer);
#else
        ce = cudaGraphAddNode(&while_node, graph_, nullptr, 0u, &outer);
#endif
        if (ce != cudaSuccess || !outer.conditional.phGraph_out || !outer.conditional.phGraph_out[0]) {
            return fail("CondLoopRunner::build: cudaGraphAddNode(While) failed", ce);
        }
        cudaGraph_t body = outer.conditional.phGraph_out[0];

        // Node 0: k_cond_draft_prep(d_state_, d_pos, d_df_kv_len, d_anchor_id)
        const CondLoopState* st_cptr = d_state_;
        int32_t* p_pos = b.d_pos;
        int32_t* p_df_kv_len = b.d_df_kv_len;
        int32_t* p_anchor = b.d_anchor_id;
        void* args0[4] = {&st_cptr, &p_pos, &p_df_kv_len, &p_anchor};
        cudaKernelNodeParams kp0{};
        kp0.func = reinterpret_cast<void*>(detail::k_cond_draft_prep);
        kp0.gridDim = dim3(1u, 1u, 1u);
        kp0.blockDim = dim3(32u, 1u, 1u);
        kp0.kernelParams = args0;
        cudaGraphNode_t n0 = nullptr;
        ce = cudaGraphAddKernelNode(&n0, body, nullptr, 0u, &kp0);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphAddKernelNode(draft_prep) failed", ce);
        }

        // Node 1: Child Graph 1 — Draft Propose
        cudaGraphNode_t n1 = nullptr;
        ce = cudaGraphAddChildGraphNode(&n1, body, &n0, 1u, b.graph_draft_raw);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphAddChildGraphNode(draft) failed", ce);
        }

        // Node 2: k_cond_verify_prep(d_state_, d_df_ids, d_tok_ids, d_pos)
        const int32_t* p_df_ids = b.d_df_ids;
        int32_t* p_tok_ids = b.d_tok_ids;
        void* args2[4] = {&st_cptr, &p_df_ids, &p_tok_ids, &p_pos};
        cudaKernelNodeParams kp2{};
        kp2.func = reinterpret_cast<void*>(detail::k_cond_verify_prep);
        kp2.gridDim = dim3(1u, 1u, 1u);
        kp2.blockDim = dim3(32u, 1u, 1u);
        kp2.kernelParams = args2;
        cudaGraphNode_t n2 = nullptr;
        ce = cudaGraphAddKernelNode(&n2, body, &n1, 1u, &kp2);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphAddKernelNode(verify_prep) failed", ce);
        }

        // Node 3: Child Graph 2 — Target Verify (T=16, capture_taps=true, AllGreedyArgmax)
        cudaGraphNode_t n3 = nullptr;
        ce = cudaGraphAddChildGraphNode(&n3, body, &n2, 1u, b.graph_verify_raw);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphAddChildGraphNode(verify) failed", ce);
        }

        // Node 4: k_cond_verify_and_publish(d_state_, d_df_ids, d_argmax_ids, d_tap_pos, d_ctrl_, repeat_handle)
        CondLoopState* st_ptr = d_state_;
        const int32_t* p_argmax = b.d_argmax_ids;
        int32_t* p_tap_pos = b.d_tap_pos ? b.d_tap_pos : b.d_pos;
        CondLoopControl* p_ctrl = d_ctrl_;
        void* args4[6] = {&st_ptr, &p_df_ids, &p_argmax, &p_tap_pos, &p_ctrl, &repeat_handle};
        cudaKernelNodeParams kp4{};
        kp4.func = reinterpret_cast<void*>(detail::k_cond_verify_and_publish);
        kp4.gridDim = dim3(1u, 1u, 1u);
        kp4.blockDim = dim3(32u, 1u, 1u);
        kp4.kernelParams = args4;
        cudaGraphNode_t n4 = nullptr;
        ce = cudaGraphAddKernelNode(&n4, body, &n3, 1u, &kp4);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build: cudaGraphAddKernelNode(verify_and_publish) failed", ce);
        }

        // Node 5 (optional): Child Graph 3 — Fixed T=16 Draft Tap Ingest at old_df_pos
        if (b.graph_tap_ingest_raw != nullptr) {
            cudaGraphNode_t n5 = nullptr;
            ce = cudaGraphAddChildGraphNode(&n5, body, &n4, 1u, b.graph_tap_ingest_raw);
            if (ce != cudaSuccess) {
                return fail("CondLoopRunner::build: cudaGraphAddChildGraphNode(tap_ingest) failed", ce);
            }
        }

        ce = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
        if (ce != cudaSuccess || !exec_) {
            return fail("CondLoopRunner::build: cudaGraphInstantiate failed", ce);
        }

        ready_ = true;
        return true;
    }

    // Builds and instantiates the reusable CUDA 13 conditional While graph by capturing the
    // entire loop body directly into `outer.conditional.phGraph_out[0]` via
    // `cudaStreamBeginCaptureToGraph` (avoids CUDA 13 child-graph restrictions inside While loops).
    bool build_from_capture(const CondLoopCaptureBindings& b,
                            cudaStream_t cap_stream,
                            const std::function<void()>& emit_draft,
                            const std::function<void()>& emit_verify,
                            const std::function<void()>& emit_tap_ingest,
                            std::string* err_out = nullptr,
                            int32_t initial_output_capacity = kDefaultOutputCapacity) {
        reset();
        auto fail = [&](const std::string& msg, cudaError_t err = cudaSuccess) -> bool {
            if (err_out) {
                if (err != cudaSuccess) {
                    *err_out = msg + ": " + cudaGetErrorString(err);
                } else {
                    *err_out = msg;
                }
            }
            (void)cudaGetLastError();
            reset();
            return false;
        };

        if (!cap_stream || !emit_draft || !emit_verify ||
            !b.d_pos || !b.d_df_kv_len || !b.d_anchor_id ||
            !b.d_df_ids || !b.d_tok_ids || !b.d_argmax_ids) {
            return fail("CondLoopRunner::build_from_capture: missing required bindings or callbacks");
        }
        if (emit_tap_ingest &&
            !draft_ring_cap_valid(b.draft_kv_ring_cap, b.draft_sw_win, b.max_ctx)) {
            return fail("CondLoopRunner::build_from_capture: draft_kv_ring_cap (" +
                        std::to_string(b.draft_kv_ring_cap) +
                        ") must be >= draft_sw_win + 32 (" +
                        std::to_string(b.draft_sw_win + kMinDraftRingHeadroom) +
                        ") for fixed T=16 tap ingest");
        }

        cudaError_t ce = cudaSetDevice(b.device);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaSetDevice failed", ce);
        }
        if (!device_supported(b.device)) {
            return fail("CondLoopRunner::build_from_capture: requires compute capability >= 7.0 (Volta+)");
        }
        dev_ = b.device;

        const int32_t cap = (std::max)(initial_output_capacity, static_cast<int32_t>(kBlockSize));
        ce = cudaMalloc(&d_state_, sizeof(CondLoopState));
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaMalloc(CondLoopState) failed", ce);
        }
        ce = cudaHostAlloc(reinterpret_cast<void**>(&h_ctrl_), sizeof(CondLoopControl), cudaHostAllocMapped);
        if (ce == cudaSuccess) {
            ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctrl_), h_ctrl_, 0);
        }
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaHostAlloc(CondLoopControl) failed", ce);
        }
        h_ctrl_->count = 0u;
        h_ctrl_->cancel = 0u;

        if (!ensure_output_capacity_locked(cap)) {
            return fail("CondLoopRunner::build_from_capture: cudaHostAlloc(out_tokens) failed", cudaGetLastError());
        }
        ce = cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaEventCreateWithFlags failed", ce);
        }

        ce = cudaGraphCreate(&graph_, 0);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaGraphCreate failed", ce);
        }
        cudaGraphConditionalHandle repeat_handle = 0;
        ce = cudaGraphConditionalHandleCreate(&repeat_handle, graph_, 1u, cudaGraphCondAssignDefault);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaGraphConditionalHandleCreate failed", ce);
        }

        cudaGraphNodeParams outer{};
        outer.type = cudaGraphNodeTypeConditional;
        outer.conditional.handle = repeat_handle;
        outer.conditional.type = cudaGraphCondTypeWhile;
        outer.conditional.size = 1u;
        cudaGraphNode_t while_node = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
        ce = cudaGraphAddNode(&while_node, graph_, nullptr, nullptr, 0u, &outer);
#else
        ce = cudaGraphAddNode(&while_node, graph_, nullptr, 0u, &outer);
#endif
        if (ce != cudaSuccess || !outer.conditional.phGraph_out || !outer.conditional.phGraph_out[0]) {
            return fail("CondLoopRunner::build_from_capture: cudaGraphAddNode(While) failed", ce);
        }
        cudaGraph_t body = outer.conditional.phGraph_out[0];

        ce = cudaStreamBeginCaptureToGraph(
            cap_stream, body, nullptr, nullptr, 0u, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaStreamBeginCaptureToGraph failed", ce);
        }

        int32_t* p_tap_pos = b.d_tap_pos ? b.d_tap_pos : b.d_pos;
        cudaGraph_t captured = nullptr;
        try {
            detail::k_cond_draft_prep<<<1, 32, 0, cap_stream>>>(
                d_state_, b.d_pos, b.d_df_kv_len, b.d_anchor_id);
            emit_draft();
            detail::k_cond_verify_prep<<<1, 32, 0, cap_stream>>>(
                d_state_, b.d_df_ids, b.d_tok_ids, b.d_pos);
            emit_verify();
            detail::k_cond_verify_and_publish<<<1, 32, 0, cap_stream>>>(
                d_state_, b.d_df_ids, b.d_argmax_ids, p_tap_pos, d_ctrl_, repeat_handle);
            if (emit_tap_ingest) {
                emit_tap_ingest();
            }
        } catch (const std::exception& e) {
            (void)cudaStreamEndCapture(cap_stream, &captured);
            return fail(std::string("CondLoopRunner::build_from_capture: capture callback threw: ") + e.what());
        } catch (...) {
            (void)cudaStreamEndCapture(cap_stream, &captured);
            return fail("CondLoopRunner::build_from_capture: capture callback threw unknown exception");
        }

        ce = cudaStreamEndCapture(cap_stream, &captured);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaStreamEndCapture failed", ce);
        }

        ce = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
        if (ce != cudaSuccess || !exec_) {
            size_t n_body = 0;
            std::string diag;
            if (cudaGraphGetNodes(body, nullptr, &n_body) == cudaSuccess && n_body > 0) {
                std::vector<cudaGraphNode_t> nodes(n_body);
                if (cudaGraphGetNodes(body, nodes.data(), &n_body) == cudaSuccess) {
                    int cnt_kern = 0, cnt_mcpy = 0, cnt_mset = 0, cnt_child = 0, cnt_other = 0;
                    for (size_t i = 0; i < n_body; ++i) {
                        cudaGraphNodeType nt = cudaGraphNodeTypeEmpty;
                        if (cudaGraphNodeGetType(nodes[i], &nt) == cudaSuccess) {
                            if (nt == cudaGraphNodeTypeKernel) ++cnt_kern;
                            else if (nt == cudaGraphNodeTypeMemcpy) ++cnt_mcpy;
                            else if (nt == cudaGraphNodeTypeMemset) ++cnt_mset;
                            else if (nt == cudaGraphNodeTypeGraph) ++cnt_child;
                            else ++cnt_other;
                        }
                    }
                    diag = " [body_nodes=" + std::to_string(n_body) +
                           " kern=" + std::to_string(cnt_kern) +
                           " mcpy=" + std::to_string(cnt_mcpy) +
                           " mset=" + std::to_string(cnt_mset) +
                           " child=" + std::to_string(cnt_child) +
                           " other=" + std::to_string(cnt_other) + "]";
                }
            }
            return fail("CondLoopRunner::build_from_capture: cudaGraphInstantiate failed" + diag, ce);
        }
        ce = cudaGraphUpload(exec_, cap_stream);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_from_capture: cudaGraphUpload failed", ce);
        }

        ready_ = true;
        return true;
    }

    // Builds and instantiates a zero-host-sync CUDA 12.4+/13.0 conditional While graph for greedy
    // tree-16 speculative decoding (adaptive chain floor + tree verify + conditional KV/tap compaction
    // + fixed T=16 draft tap ingest).
    bool build_tree_from_capture(const CondLoopTreeCaptureBindings& b,
                                 cudaStream_t cap_stream,
                                 const std::function<void()>& emit_draft,
                                 const std::function<void()>& emit_verify,
                                 const std::function<void()>& emit_compact_and_tap_ingest,
                                 std::string* err_out = nullptr,
                                 int32_t initial_output_capacity = kDefaultOutputCapacity) {
        reset();
        auto fail = [&](const std::string& msg, cudaError_t err = cudaSuccess) -> bool {
            if (err_out) {
                if (err != cudaSuccess) {
                    *err_out = msg + ": " + cudaGetErrorString(err);
                } else {
                    *err_out = msg;
                }
            }
            (void)cudaGetLastError();
            reset();
            return false;
        };

        if (!cap_stream || !emit_draft || !emit_verify ||
            !b.d_pos || !b.d_df_kv_len || !b.d_anchor_id ||
            !b.d_df_ids || !b.d_tok_ids || !b.d_argmax_ids ||
            !b.d_tree_parent || !b.d_tree_n_nodes ||
            !b.d_tree_win_slots || !b.d_tree_keep) {
            return fail("CondLoopRunner::build_tree_from_capture: missing required bindings or callbacks");
        }
        if (emit_compact_and_tap_ingest &&
            !draft_ring_cap_valid(b.draft_kv_ring_cap, b.draft_sw_win, b.max_ctx)) {
            return fail("CondLoopRunner::build_tree_from_capture: draft_kv_ring_cap must be >= draft_sw_win + 32");
        }

        cudaError_t ce = cudaSetDevice(b.device);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaSetDevice failed", ce);
        }
        if (!device_supported(b.device)) {
            return fail("CondLoopRunner::build_tree_from_capture: requires compute capability >= 7.0 (Volta+)");
        }
        dev_ = b.device;

        const int32_t cap = (std::max)(initial_output_capacity, static_cast<int32_t>(kBlockSize));
        ce = cudaMalloc(&d_state_, sizeof(CondLoopState));
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaMalloc(CondLoopState) failed", ce);
        }
        ce = cudaHostAlloc(reinterpret_cast<void**>(&h_ctrl_), sizeof(CondLoopControl), cudaHostAllocMapped);
        if (ce == cudaSuccess) {
            ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctrl_), h_ctrl_, 0);
        }
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaHostAlloc(CondLoopControl) failed", ce);
        }
        h_ctrl_->count = 0u;
        h_ctrl_->cancel = 0u;

        if (!ensure_output_capacity_locked(cap)) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaHostAlloc(out_tokens) failed", cudaGetLastError());
        }
        ce = cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaEventCreateWithFlags failed", ce);
        }

        ce = cudaGraphCreate(&graph_, 0);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaGraphCreate failed", ce);
        }
        cudaGraphConditionalHandle repeat_handle = 0;
        ce = cudaGraphConditionalHandleCreate(&repeat_handle, graph_, 1u, cudaGraphCondAssignDefault);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaGraphConditionalHandleCreate failed", ce);
        }

        cudaGraphNodeParams outer{};
        outer.type = cudaGraphNodeTypeConditional;
        outer.conditional.handle = repeat_handle;
        outer.conditional.type = cudaGraphCondTypeWhile;
        outer.conditional.size = 1u;
        cudaGraphNode_t while_node = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
        ce = cudaGraphAddNode(&while_node, graph_, nullptr, nullptr, 0u, &outer);
#else
        ce = cudaGraphAddNode(&while_node, graph_, nullptr, 0u, &outer);
#endif
        if (ce != cudaSuccess || !outer.conditional.phGraph_out || !outer.conditional.phGraph_out[0]) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaGraphAddNode(While) failed", ce);
        }
        cudaGraph_t body = outer.conditional.phGraph_out[0];

        ce = cudaStreamBeginCaptureToGraph(
            cap_stream, body, nullptr, nullptr, 0u, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaStreamBeginCaptureToGraph failed", ce);
        }

        int32_t* p_tap_pos = b.d_tap_pos ? b.d_tap_pos : b.d_pos;
        cudaGraph_t captured = nullptr;
        try {
            detail::k_cond_tree_draft_prep<<<1, 32, 0, cap_stream>>>(
                d_state_, b.d_pos, b.d_df_kv_len, b.d_anchor_id, b.d_tree_chain_floor);
            emit_draft();
            detail::k_cond_verify_prep<<<1, 32, 0, cap_stream>>>(
                d_state_, b.d_df_ids, b.d_tok_ids, b.d_pos);
            emit_verify();
            detail::k_cond_tree_verify_and_publish<<<1, 32, 0, cap_stream>>>(
                d_state_, b.d_df_ids, b.d_tree_parent, b.d_tree_depth, b.d_tree_n_nodes, b.d_tree_top1_prob,
                b.d_argmax_ids, b.d_tree_win_slots, b.d_tree_keep, b.d_pos, p_tap_pos, d_ctrl_, repeat_handle);
            if (emit_compact_and_tap_ingest) {
                emit_compact_and_tap_ingest();
            }
        } catch (const std::exception& e) {
            (void)cudaStreamEndCapture(cap_stream, &captured);
            return fail(std::string("CondLoopRunner::build_tree_from_capture: capture callback threw: ") + e.what());
        } catch (...) {
            (void)cudaStreamEndCapture(cap_stream, &captured);
            return fail("CondLoopRunner::build_tree_from_capture: capture callback threw unknown exception");
        }

        ce = cudaStreamEndCapture(cap_stream, &captured);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaStreamEndCapture failed", ce);
        }

        ce = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
        if (ce != cudaSuccess || !exec_) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaGraphInstantiate failed", ce);
        }
        ce = cudaGraphUpload(exec_, cap_stream);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::build_tree_from_capture: cudaGraphUpload failed", ce);
        }

        ready_ = true;
        return true;
    }

    // Launches the conditional While graph on `stream`, streams emitted tokens live to `on_token`
    // (returning false from `on_token` or true from `should_cancel` requests early clean exit),
    // synchronizes on completion, and returns the exact final CondLoopState in `state_io`.
    // Stops early before `pos + 16 > state_io.kv_mapped_limit` so host can call ensure_kv_mapped()
    // and re-enter cleanly.
    bool run(CondLoopState& state_io,
             cudaStream_t stream,
             const std::function<bool(int32_t)>& on_token = {},
             const std::function<bool()>& should_cancel = {},
             std::string* err_out = nullptr,
             int timeout_seconds = 120) {
        auto fail = [&](const std::string& msg, cudaError_t err = cudaSuccess) -> bool {
            if (err_out) {
                if (err != cudaSuccess) {
                    *err_out = msg + ": " + cudaGetErrorString(err);
                } else {
                    *err_out = msg;
                }
            }
            (void)cudaGetLastError();
            return false;
        };
        if (!ready_ || !exec_) {
            return fail("CondLoopRunner::run: runner not built");
        }
        const int32_t pos_limit =
            (state_io.kv_mapped_limit > 0 && state_io.kv_mapped_limit < state_io.max_ctx)
                ? state_io.kv_mapped_limit
                : state_io.max_ctx;
        const int32_t min_rem = (state_io.min_remaining_round > 1) ? state_io.min_remaining_round : 1;
        if (state_io.remaining < min_rem || state_io.pos + kBlockSize > pos_limit) {
            // Caller should handle tail or grow elastic KV before entering loop.
            state_io.produced = 0;
            state_io.rounds = 0;
            state_io.accepted_total = 0;
            state_io.offered_total = 0;
            return true;
        }

        cudaError_t ce = cudaSetDevice(dev_);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::run: cudaSetDevice failed", ce);
        }

        const int32_t needed_cap = state_io.remaining + kBlockSize;
        if (needed_cap > out_tok_cap_ && !ensure_output_capacity_locked(needed_cap)) {
            return fail("CondLoopRunner::run: failed to grow mapped output token buffer", cudaGetLastError());
        }

        state_io.produced = 0;
        state_io.rounds = 0;
        state_io.accepted_total = 0;
        state_io.offered_total = 0;
        state_io.stopped = 0;
        state_io.tree_fork_wins = 0;
        const uint32_t m_en = state_io.metrics.enabled;
        state_io.metrics = CondLoopMetrics{};
        state_io.metrics.enabled = m_en;
        state_io.max_output_tokens = out_tok_cap_;
        state_io.out_tokens = d_tokens_;

        detail::host_store_release(&h_ctrl_->count, 0u);
        detail::host_store_release(&h_ctrl_->cancel, 0u);

        ce = cudaMemcpyAsync(d_state_, &state_io, sizeof(CondLoopState), cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::run: H2D CondLoopState failed", ce);
        }
        ce = cudaGraphLaunch(exec_, stream);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::run: cudaGraphLaunch failed", ce);
        }
        ce = cudaEventRecord(done_ev_, stream);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::run: cudaEventRecord failed", ce);
        }

        uint32_t emitted = 0u;
        bool cancel_sent = false;
        auto last_progress = std::chrono::steady_clock::now();

        for (;;) {
            if (!cancel_sent && should_cancel && should_cancel()) {
                detail::host_store_release(&h_ctrl_->cancel, 1u);
                cancel_sent = true;
            }
            const uint32_t avail = detail::host_load_acquire(&h_ctrl_->count);
            if (avail > emitted) {
                const uint32_t safe_avail = (std::min)(avail, static_cast<uint32_t>(out_tok_cap_));
                while (emitted < safe_avail) {
                    const int32_t tok = h_tokens_[emitted++];
                    if (on_token && !on_token(tok)) {
                        if (!cancel_sent) {
                            detail::host_store_release(&h_ctrl_->cancel, 1u);
                            cancel_sent = true;
                        }
                    }
                }
                last_progress = std::chrono::steady_clock::now();
            }

            const cudaError_t q = cudaEventQuery(done_ev_);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) {
                detail::host_store_release(&h_ctrl_->cancel, 1u);
                (void)cudaStreamSynchronize(stream);
                return fail("CondLoopRunner::run: cudaEventQuery failed", q);
            }
            if (timeout_seconds > 0 &&
                std::chrono::steady_clock::now() - last_progress > std::chrono::seconds(timeout_seconds)) {
                detail::host_store_release(&h_ctrl_->cancel, 1u);
                (void)cudaStreamSynchronize(stream);
                return fail("CondLoopRunner::run: GPU speculative loop progress timeout");
            }
            std::this_thread::yield();
        }

        ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::run: cudaStreamSynchronize failed", ce);
        }
        ce = cudaMemcpy(&state_io, d_state_, sizeof(CondLoopState), cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            return fail("CondLoopRunner::run: D2H CondLoopState failed", ce);
        }

        // Drain any tokens published right as the final round completed.
        const uint32_t final_avail = (std::min)(
            static_cast<uint32_t>((std::max)(0, state_io.produced)),
            static_cast<uint32_t>(out_tok_cap_));
        while (emitted < final_avail) {
            const int32_t tok = h_tokens_[emitted++];
            if (on_token) (void)on_token(tok);
        }
        return true;
    }

private:
    bool ensure_output_capacity_locked(int32_t needed) {
        if (needed <= out_tok_cap_ && h_tokens_ && d_tokens_) return true;
        int32_t new_cap = (out_tok_cap_ > 0) ? out_tok_cap_ : kDefaultOutputCapacity;
        while (new_cap < needed) {
            if (new_cap > (INT32_MAX >> 1)) {
                new_cap = needed;
                break;
            }
            new_cap <<= 1;
        }
        int32_t* new_h = nullptr;
        int32_t* new_d = nullptr;
        if (cudaHostAlloc(reinterpret_cast<void**>(&new_h),
                          static_cast<size_t>(new_cap) * sizeof(int32_t),
                          cudaHostAllocMapped) != cudaSuccess) {
            return false;
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&new_d), new_h, 0) != cudaSuccess) {
            (void)cudaFreeHost(new_h);
            return false;
        }
        if (h_tokens_) {
            (void)cudaFreeHost(h_tokens_);
        }
        h_tokens_ = new_h;
        d_tokens_ = new_d;
        out_tok_cap_ = new_cap;
        return true;
    }

    int dev_ = -1;
    bool ready_ = false;
    int32_t out_tok_cap_ = 0;

    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    cudaEvent_t done_ev_ = nullptr;

    CondLoopState* d_state_ = nullptr;
    CondLoopControl* h_ctrl_ = nullptr;
    CondLoopControl* d_ctrl_ = nullptr;
    int32_t* h_tokens_ = nullptr;
    int32_t* d_tokens_ = nullptr;
};

#else // CUDART_VERSION < 13000

class CondLoopRunner {
public:
    CondLoopRunner() = default;
    ~CondLoopRunner() = default;
    CondLoopRunner(const CondLoopRunner&) = delete;
    CondLoopRunner& operator=(const CondLoopRunner&) = delete;

    bool ready() const noexcept { return false; }
    int32_t output_capacity() const noexcept { return 0; }
    void reset() noexcept {}

    bool build(const CondLoopBindings&, std::string* err_out = nullptr,
               int32_t = kDefaultOutputCapacity) {
        if (err_out) *err_out = "CondLoopRunner requires CUDA 13.0+ conditional graphs";
        return false;
    }

    bool build_from_capture(const CondLoopCaptureBindings&, cudaStream_t,
                            const std::function<void()>&,
                            const std::function<void()>&,
                            const std::function<void()>&,
                            std::string* err_out = nullptr,
                            int32_t = kDefaultOutputCapacity) {
        if (err_out) *err_out = "CondLoopRunner requires CUDA 12.4+ conditional graphs";
        return false;
    }

    bool build_tree_from_capture(const CondLoopTreeCaptureBindings&, cudaStream_t,
                                 const std::function<void()>&,
                                 const std::function<void()>&,
                                 const std::function<void()>&,
                                 std::string* err_out = nullptr,
                                 int32_t = kDefaultOutputCapacity) {
        if (err_out) *err_out = "CondLoopRunner requires CUDA 12.4+ conditional graphs";
        return false;
    }

    bool run(CondLoopState&, cudaStream_t,
             const std::function<bool(int32_t)>& = {},
             const std::function<bool()>& = {},
             std::string* err_out = nullptr,
             int = 120) {
        if (err_out) *err_out = "CondLoopRunner requires CUDA 13.0+ conditional graphs";
        return false;
    }
};

#endif // CUDART_VERSION >= 13000

} // namespace strata::glimmer::condloop
