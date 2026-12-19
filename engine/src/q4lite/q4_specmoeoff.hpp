// src/q4lite/q4_specmoeoff.hpp - Phase 2 PR 2.3: SpecMoEOff++ & MoRE Hybrid Offload Engine for 8-24 GB Consumer GPUs.
//
// Four switch-gated subsystems (all OFF by default when STRATA_Q4_ARCH is unset/0 and individual switches are unset):
//   1. STRATA_Q4_SPECMOEOFF     : Hybrid CPU MoE pool (AVX-512/AVX2/NEON/scalar) + mapped-host doorbell + multi-hit
//                                 (>= 2 tokens) win_mode expert deduplication onto double-buffered dma_stream VRAM slabs.
//   2. STRATA_Q4_MORE_PREFETCH  : MoRE (arXiv:2609.18176v2, CKA=0.91) 1-layer-ahead speculative router prefetch (layers 0..23).
//   3. STRATA_Q4_PLE_SPEC_BATCH : Speculative batch NVMe PLE prefetch (16*(k+1) rows) + compact 72-B IQ4_NL GPU dequant on ple_copy_stream.
//   4. STRATA_Q4_ASYNC_ELASTIC  : Non-blocking async ElasticExperts::tick() promotions on promo_stream (implemented in q4_elastic.cu).
//      STRATA_Q4_DYN_DRAFT_K    : SpecMoEOff rolling-EMA dynamic draft-length controller k*(s) in {2, 3, 4, 6, 8}.
//
// Exact / Fast contract (AGENT-RULES-GPU.md §§1-2):
//   - STRATA_Q4_ARCH unset/0 & sub-switches unset -> 0.2.29 behavior 100% unchanged.
//   - STRATA_Q4_ARCH_EXACT=1 or STRATA_EXACT=1    -> exact FP32 CPU/GPU reduction order (0-ULP vs switch-off).
#pragma once

#include "q4_model.hpp"
#include "q4_moe_cpu.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/q4lite/q4_ple.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace strata::kernels { class PleTable; }

namespace strata::q4lite::specmoeoff {

// ---- Switch & tuning helpers (read once at startup) ----
inline bool env_tri_bool(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return dflt;
    return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
}

inline int env_int_cfg(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e && e[0]) ? std::atoi(e) : dflt;
}

inline bool arch_master_on() {
#ifdef STRATA_RTX30_CUDA
    static const bool on = env_tri_bool("STRATA_Q4_ARCH", false) || strata::core::rtx30_q4_active();
#else  // not STRATA_RTX30_CUDA: the base text
    static const bool on = env_tri_bool("STRATA_Q4_ARCH", false);
#endif  // STRATA_RTX30_CUDA
    return on;
}

inline bool exact_mode() {
    static const bool ex = env_tri_bool("STRATA_Q4_ARCH_EXACT", false) ||
                           env_tri_bool("STRATA_EXACT", false) ||
#ifdef STRATA_RTX30_CUDA
                           env_tri_bool("STRATA_Q4_SPECMOEOFF_EXACT", false) ||
                           strata::core::rtx30_q4_exact();
#else  // not STRATA_RTX30_CUDA: the base text
                           env_tri_bool("STRATA_Q4_SPECMOEOFF_EXACT", false);
#endif  // STRATA_RTX30_CUDA
    return ex;
}

inline bool specmoeoff_on() {
    static const bool on = env_tri_bool("STRATA_Q4_SPECMOEOFF", arch_master_on());
    return on;
}

inline bool more_prefetch_on() {
    static const bool on = env_tri_bool("STRATA_Q4_MORE_PREFETCH", arch_master_on());
    return on;
}

inline bool ple_spec_batch_on() {
    static const bool on = env_tri_bool("STRATA_Q4_PLE_SPEC_BATCH", arch_master_on());
    return on;
}

inline bool async_elastic_on() {
    static const bool on = env_tri_bool("STRATA_Q4_ASYNC_ELASTIC", arch_master_on());
    return on;
}

inline bool dyn_draft_k_on() {
    static const bool on = env_tri_bool("STRATA_Q4_DYN_DRAFT_K", arch_master_on());
    return on;
}

inline int multi_hit_threshold() {
    static const int v = [] {
        const int x = env_int_cfg("STRATA_Q4_SPECMOEOFF_MULTI_HIT", 2);
        return x < 1 ? 2 : x;
    }();
    return v;
}

inline int more_max_layer() {
    static const int v = [] {
        const int x = env_int_cfg("STRATA_Q4_MORE_MAX_LAYER", 24);
        return x < 0 ? 0 : (x > 40 ? 40 : x);
    }();
    return v;
}

inline int more_max_experts() {
    static const int v = [] {
        const int x = env_int_cfg("STRATA_Q4_MORE_MAX_EXP", 8);
        return x < 1 ? 1 : (x > 32 ? 32 : x);
    }();
    return v;
}

inline bool doorbell_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = env_tri_bool("STRATA_Q4_SPECMOEOFF_DOORBELL", false);
#else
    static const bool on = env_tri_bool("STRATA_Q4_SPECMOEOFF_DOORBELL", true);
#endif
    return on && specmoeoff_on();
}

inline bool stats_enabled() {
    static const bool on = env_tri_bool("STRATA_Q4_SPECMOEOFF_STATS", false);
    return on;
}

// Verify windows (linear win_req and tree_req, N = 2..16) execute SpecMoEOff++ host-coupled hybrid MoE eagerly when host experts exist
// (whereas N == 1 decode graphs use the mapped-host DoorbellBlock, and full-VRAM experts_host == 0 keeps static verify graphs).
#define Q4_SPECMOEOFF_HAS_WIN_GRAPH_GUARD 1
inline constexpr bool hybrid_verify_window_active(bool spec_on, bool hybrid_ready, int experts_host, bool has_stager, int N) {
    return spec_on && hybrid_ready && experts_host > 0 && !has_stager && N >= 2 && N <= 16;
}
inline constexpr bool verify_window_graphs_allowed(bool graphs_on, bool profile_on, bool hybrid_win_active) {
    return graphs_on && !profile_on && !hybrid_win_active;
}

// ---- GPU Compact IQ4_NL PLE Dequant (72 B/row for head_dim=128 in q4_lite, 90 B/row for head_dim=160) ----
// 0-ULP bit-identical to strata::kernels::iq4nl_dequant_row.
void ple_iq4nl_dequant_gpu(const uint8_t* d_raw, int64_t total_rows, int head_dim, int row_bytes, float* d_out, cudaStream_t s);

// ---- SpecMoEOff Dynamic Draft-Length Controller k*(s) in {2, 3, 4, 6, 8} ----
class DynDraftKController {
public:
    static constexpr int kNumCandidates = 5;
    static constexpr int kCandidates[kNumCandidates] = {2, 3, 4, 6, 8};

    explicit DynDraftKController(bool is_block_drafter = false);

    void reset(int initial_k = 3);
    void set_block_drafter(bool is_block) { is_block_drafter_ = is_block; }

    // Calibrate prior latency coefficients (optional; online EMA refines them automatically).
    void set_latency_priors(double draft_base_ms, double draft_step_ms,
                            double verify_base_ms, double verify_per_tok_ms,
                            double ctx_slope_ms_per_1k);

    // Record one completed speculative round.
    void observe(int k_used, int keep, double draft_ms, double verify_ms, int ctx_len);

    // Select k* in {2, 3, 4, 6, 8} (<= max_k) maximizing sum_{j=0}^{k} alpha^j / (t_draft(k) + t_verify(k+1, ctx)).
    int choose_k(int ctx_len, int max_k);

    // Pure analytical evaluation for unit testing / diagnostics.
    double expected_tokens(int k) const;
    double predicted_draft_ms(int k) const;
    double predicted_verify_ms(int M, int ctx_len) const;
    double score_k(int k, int ctx_len) const;

    double alpha_ema() const { return alpha_ema_; }
    int current_k() const { return current_k_; }
    int rounds() const { return rounds_; }

private:
    bool is_block_drafter_ = false;
    double alpha_ema_ = 0.70;
    double draft_base_ms_ = 0.40;
    double draft_step_ms_ = 0.55;
    double verify_base_ms_ = 12.0;
    double verify_per_tok_ms_ = 1.8;
    double ctx_slope_ms_per_1k_ = 0.04;
    double verify_bucket_ms_[9] = {};
    int verify_bucket_n_[9] = {};
    int current_k_ = 3;
    int dwell_ = 0;
    int rounds_ = 0;
};

// ---- Runtime telemetry ----
struct SpecMoEOffStats {
    uint64_t hybrid_layers = 0;
    uint64_t vram_pairs = 0;
    uint64_t multihit_dma_experts = 0;
    uint64_t multihit_dma_pairs = 0;
    uint64_t cpu_single_experts = 0;
    uint64_t cpu_single_pairs = 0;
    uint64_t more_predicted = 0;
    uint64_t more_hits = 0;
    uint64_t more_hit_pairs = 0;
    uint64_t doorbell_layers = 0;
    uint64_t ple_spec_batches = 0;
    uint64_t ple_compact_rows = 0;
};

// ---- SpecMoEOff++ & MoRE Engine Runtime ----
class SpecMoEOffEngine {
public:
    SpecMoEOffEngine();
    ~SpecMoEOffEngine();
    SpecMoEOffEngine(const SpecMoEOffEngine&) = delete;
    SpecMoEOffEngine& operator=(const SpecMoEOffEngine&) = delete;

    bool init(const GpuModel& model, int max_tokens, int device, std::string& err);
    void destroy();

    // Refresh host-slab pointer table after ElasticExperts::publish / tick swaps.
    void sync_slabs(const GpuModel& model);

    // Reset per-forward MoRE lookahead staging state (call at start of each forward/verify pass).
    void begin_forward();

    // Subsystem 1 (N=1 CUDA-Graph Doorbell):
    bool doorbell_ready() const;
    void ring_doorbell(int il, int N, const int* d_ridx, const float* d_xr, cudaStream_t st);
    void wait_scatter_doorbell(int N, float* d_ye, cudaStream_t st);

    // Subsystem 2 (MoRE CKA=0.91 1-layer-ahead speculative router prefetch):
    // Call at start of layer `il` (after hc_attn read produces `d_x_in` [N, D]).
    void more_prefetch_next(const GpuModel& model, int il, int N, const float* d_x_in, cudaStream_t st);

    // Subsystem 1 + 2 (Deduplicated Hybrid GPU-VRAM + dma_stream Multi-Hit + CPU-DDR5 Single-Hit MoE):
    // `launch_gpu_moe(slab_ptrs, grouped_min_n)` executes GPU MoE kernels on stream `st` for non-null entries of `slab_ptrs`.
    bool hybrid_ready() const;
    bool run_moe_hybrid(const GpuModel& model, int il, int N, const int* d_ridx, const float* d_xr,
                        float* d_ye, cudaStream_t st,
                        const std::function<void(const uint8_t* const*, int)>& launch_gpu_moe);

    // Subsystem 3 (Speculative Batch NVMe PLE Prefetch + Compact 72-B IQ4_NL GPU Dequant on ple_copy_stream):
    bool ple_compact_ready() const;
    bool ple_issue_spec_batch(strata::kernels::PleTable* ple, const PleHash& hash,
                              const int32_t* ids, int N, const int32_t* ctx, int32_t img_tok = -1);
    bool ple_matches_batch(const int32_t* ids, int N, const int32_t* ctx) const;
    bool ple_collect_upload_dequant(strata::kernels::PleTable* ple, float* d_ple_emb,
                                    int N, int ple_dim, cudaStream_t st, std::string& err);
    void ple_cancel_batch(strata::kernels::PleTable* ple);

    const SpecMoEOffStats& stats() const;
    std::string report() const;

private:
    struct Impl;
    Impl* p_ = nullptr;
};

// Built-in self-test invoked by `strata-q4-lite --specmoeoff-selftest` (tests CPU SIMD parity across all 8 codecs,
// GPU IQ4_NL 72-B PLE dequant bit-exactness, PLE hash EOS/image rules, and DynDraftKController solver).
bool specmoeoff_selftest(int device, std::string& report);

}  // namespace strata::q4lite::specmoeoff
