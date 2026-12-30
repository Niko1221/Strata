// Cleanroom C8: CUDA 13 Conditional-Graph Device-Side DflyDrafter Loop + 2-Branch Confidence Tree.
//
// Executes `propose -> verify -> accept/compact -> continue` entirely on GPU inside a single
// CUDA 13 `cudaGraphCondTypeWhile` conditional graph with ZERO host round-trips per accepted chain,
// plus full 2-branch confidence fork tree integration (`dfly_tree.hpp`) guaranteeing `TVD = 0`
// lossless greedy & stochastic residual rejection verification!
//
// Compiles cleanly on BOTH CUDA 13.0+ (native `cudaGraphConditionalHandle` `WHILE` + `IF` nodes)
// and CUDA 12.x (seamless compiled fallback using the exact same device kernels for 0-bit-diff parity).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "strata/hy4flash_gguf/dfly_tree.hpp"

namespace strata::hy4_flash::dfly_cond {

constexpr int kMaxTreeNodes = DflyTreePlan::kMaxNodes;   // 16 (supports 8-node & 16-node trees)
constexpr int kMaxDraftK    = 7;                         // Hy4.1 DFly2.1 max linear draft depth
constexpr int kMaxOutputTok = 8192;                      // Max tokens emitted per single device-loop launch

/// Device-resident rooted verification tree built directly on GPU from DFly2.1 top-2 outputs.
/// Mirrors `DflyTreePlan` in `dfly_tree.hpp` bit-for-bit.
struct alignas(64) DevTreePlan {
    std::int32_t T = 1;
    std::int32_t fork_depth = -1;
    std::int32_t fork_parent = -1;
    std::int32_t branch1_len = 0;
    std::int32_t branch2_len = 0;
    std::int32_t is_tree = 0;
    std::int32_t tok[kMaxTreeNodes] = {};
    std::int32_t parent[kMaxTreeNodes] = {};
    std::int32_t depth[kMaxTreeNodes] = {};
    std::uint32_t anc_mask[kMaxTreeNodes] = {};
    float cond_prob[kMaxTreeNodes] = {};
    float reach[kMaxTreeNodes] = {};
};

/// Device-resident lossless verification & topological KV compaction verdict.
struct alignas(64) DevTreeVerdict {
    std::int32_t accepted_drafts = 0;
    std::int32_t emitted_count = 1;
    std::int32_t took_secondary = 0;
    std::int32_t stopped = 0;
    std::int32_t nonfinite = 0;
    std::int32_t last_node = 0;
    std::int32_t next_pos = 0;
    std::int32_t next_tok = 0;
    std::int32_t path[kMaxTreeNodes] = {};
    std::int32_t emitted[kMaxTreeNodes] = {};
    std::int32_t copy_count = 0;
    std::int32_t copy_src[kMaxTreeNodes] = {};
    std::int32_t copy_dst[kMaxTreeNodes] = {};
};

/// Persistent device state mutated across iterations inside the CUDA 13 `WHILE` loop.
struct alignas(64) DevLoopState {
    std::int32_t base_pos = 0;
    std::int32_t max_pos = 0;
    std::int32_t remaining = 0;
    std::int32_t anchor_tok = 0;
    std::int32_t produced = 0;
    std::int32_t rounds = 0;
    std::int32_t accepted_total = 0;
    std::int32_t offered_total = 0;
    std::int32_t tree_rounds = 0;
    std::int32_t secondary_hits = 0;
    std::int32_t stopped = 0;
    std::int32_t nonfinite = 0;
    std::uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
};

/// Pinned zero-copy host/device streaming output ring for zero-round-trip token streaming.
struct alignas(64) CondLoopOutput {
    volatile std::uint32_t count = 0;
    volatile std::uint32_t cancel = 0;
    volatile std::uint32_t finished = 0;
    volatile std::uint32_t error = 0;
    std::int32_t tokens[kMaxOutputTok] = {};
};

/// Device-side draft proposal buffers filled by the captured DFly2.1 draft subgraph each iteration.
struct DevDraftProposal {
    std::int32_t* tok1 = nullptr;         ///< [kMaxDraftK] primary drafted tokens
    float* p1 = nullptr;                  ///< [kMaxDraftK] primary conditional probs
    std::int32_t* tok2 = nullptr;         ///< [kMaxDraftK] runner-up drafted tokens (for 2-branch fork)
    float* p2 = nullptr;                  ///< [kMaxDraftK] runner-up conditional probs
    std::int32_t* target_argmax = nullptr;///< [kMaxTreeNodes] target argmax per tree node (greedy mode)
    float* target_probs = nullptr;        ///< optional [kMaxTreeNodes, vocab] normalized target probs (stochastic mode)
};

/// Configuration for `DflyCondGraphRunner`.
struct CondLoopConfig {
    int draft_k = 7;                      ///< Primary draft length (1..7)
    int max_tree_nodes = 8;               ///< Verify budget T (8 or 16)
    int vocab_size = 120832;              ///< Vocabulary size (used for stochastic residual sampling)
    int kv_dim = 576;                     ///< Element width of KV row compacted in-place on secondary-branch accept
    int max_rounds = 256;                 ///< Hard upper bound on conditional iterations per launch
    bool enable_two_branch_tree = true;   ///< Enable 2-branch confidence fork when entropy triggers
    bool stochastic = false;              ///< false: bit-exact greedy; true: exact TVD=0 multi-branch rejection sampling
    bool force_cuda12_fallback = false;   ///< Diagnostic flag to verify CUDA 12 fallback parity on CUDA 13 hosts
    DflyForkConfig fork_cfg{};            ///< Thresholds matching `dfly_tree.hpp`
};

/// Callback signature for capturing caller's DFly2.1 propose and Target verify subgraphs into the WHILE body stream.
using CaptureSubgraphFn = std::function<void(void* cuda_stream, DevLoopState* d_state,
                                             DevTreePlan* d_plan, DevDraftProposal& d_prop)>;

/// Zero-env feature telemetry & dispatch proof counters for C8.
struct DflyCondGraphStats {
    std::uint64_t cond_graph_launches = 0;
    std::uint64_t cond_graph_rounds = 0;
    std::uint64_t cond_graph_tokens = 0;
    std::uint64_t tree_fork_rounds = 0;
    std::uint64_t secondary_branch_accepts = 0;
    std::uint64_t fallback_launches = 0;
    std::uint64_t host_syncs_saved = 0;
    std::uint64_t cuda13_if_captures = 0;
    std::uint64_t gpu_greedy_verify_rounds = 0;
    std::uint64_t d2h_logits_bytes_saved = 0;
};

/// Returns true iff compiled with CUDA 13.0+ conditional graph support (`CUDART_VERSION >= 13000`).
bool compiled_with_cuda13_cond_graphs() noexcept;

/// Standalone device kernels (also callable directly by Stage 2 `dfly_loop.cpp` / unit tests):
/// 1. Build `DevTreePlan` on device from `d_state->anchor_tok` and DFly top-2 arrays (matches `select_two_branch_fork_top2`).
void launch_build_tree_plan(const DevLoopState* d_state, const std::int32_t* d_tok1, const float* d_p1,
                            const std::int32_t* d_tok2, const float* d_p2, int draft_k,
                            bool enable_tree, const DflyForkConfig& cfg,
                            DevTreePlan* d_plan, void* stream);

/// 2. 100% lossless (`TVD = 0`) device-side tree verification (greedy OR exact multi-branch residual rejection).
void launch_verify_tree(const DevLoopState* d_state, const DevTreePlan* d_plan,
                        const std::int32_t* d_target_argmax, const float* d_target_probs,
                        int vocab_size, bool stochastic,
                        const std::int32_t* d_stops, int n_stops,
                        DevTreeVerdict* d_verdict, void* stream);

/// 3. In-place topological KV compaction (`src > dst`, ascending `k` safe!) for accepted non-linear tree branch.
void launch_compact_kv_rows(float* d_kv_buf, int kv_dim, const DevTreeVerdict* d_verdict,
                            std::int32_t base_pos_override, const DevLoopState* d_state, void* stream);

/// End-to-end CUDA 13 Conditional-Graph (`WHILE`) Device-Side DFly Loop Runner.
class DflyCondGraphRunner {
public:
    DflyCondGraphRunner() = default;
    ~DflyCondGraphRunner();

    DflyCondGraphRunner(const DflyCondGraphRunner&) = delete;
    DflyCondGraphRunner& operator=(const DflyCondGraphRunner&) = delete;

    /// Capture the conditional `WHILE` loop (or prepare CUDA 12 fallback state).
    /// `capture_propose` fills `d_prop.{tok1,p1,tok2,p2}` on `cuda_stream`.
    /// `capture_verify` reads `d_plan` and fills `d_prop.target_argmax` (or `d_prop.target_probs`) + writes staged KV rows.
    /// `d_kv_buf` (optional) is compacted in-place whenever the accepted path takes the secondary tree branch!
    bool build(const CondLoopConfig& cfg,
               const CaptureSubgraphFn& capture_propose,
               const CaptureSubgraphFn& capture_verify,
               float* d_kv_buf,
               const std::vector<std::int32_t>& stop_tokens,
               std::string& err);

    /// Execute up to `remaining` tokens with ZERO host round-trips per accepted chain (on CUDA 13).
    /// Streams emitted tokens to `emit` as the GPU publishes them into mapped `CondLoopOutput`.
    bool run(std::int32_t base_pos, std::int32_t max_pos, std::int32_t anchor_tok,
             std::int32_t remaining, std::uint64_t seed,
             const std::function<void(std::int32_t)>& emit,
             DevLoopState& out_state, std::string& err);

    bool using_cuda13_cond_graph() const noexcept;
    void destroy();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Telemetry accessors.
DflyCondGraphStats stats() noexcept;
void reset_stats() noexcept;
void record_cuda13_if_capture(std::uint64_t delta = 1) noexcept;
void record_gpu_greedy_verify(std::uint64_t d2h_bytes_saved) noexcept;

}  // namespace strata::hy4_flash::dfly_cond
