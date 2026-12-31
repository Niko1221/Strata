// SPDX-License-Identifier: MIT
// qwen4_xe2_w3.hpp - Cleanroom A/B-gated Wave-3 Intel Arc Pro B70 (Xe2 / BMG) adapter for Qwen4-35B-A3B.
//
// All hooks are strictly opt-in behind env switches (default OFF until real-silicon B70 benchmarks,
// 0 B spill checks, and 64/64 lossless DFlash-2 parity verify net wins):
//   STRATA_B70_W3=1               Master opt-in for verified Wave-3 Qwen4 hooks (individual =0 overrides)
//   STRATA_B70_W3_MOE=1           Single-launch raw-GGUF masked grouped MoE + fused router (xe2_moe3 + xe2_router)
//   STRATA_B70_W3_GDN=1           1-launch fused Qwen4 GDN step + compact-WY BF16-split XMX prefill (xe2_gdn)
//   STRATA_B70_W3_IQ_DPAS=1       Fast shared-unpack IQ2/IQ3 raw-GGUF prefill DPAS (xe2_iqx)
//   STRATA_B70_W3_JOBS=1          Batched narrow-N raw-GGUF split-K GEMV (`xe2::gemm2_jobs`)
//   STRATA_B70_W3_RMSNORM_Q81=1   1-pass fused residual + RMSNorm + Q8_1 (xe2_norm3)
//   STRATA_B70_W3_QKV_ROPE_KV=1   1-launch fused Q/K/V RoPE + KV pack (xe2_kvpack)
//   STRATA_B70_W3_L0_REPLAY=1     Level-Zero recorded command-list replay + 64B Mailbox (xe2_replay)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

struct Qwen4W3MoeLayerDesc {
    int gu_type = -1;
    int d_type = -1;
    size_t up_off = 0;
    size_t down_off = 0;
};

struct Qwen4W3GemmJob {
    const uint8_t* w_raw = nullptr;
    float* y_f32 = nullptr;
    int N = 0;
};

struct Qwen4W3GdnLayerDesc {
    const float* conv_w = nullptr;   // device [C][4] taps
    const float* ssm_a = nullptr;    // device [Hv] negative rate (-exp(A_log))
    const float* dt_bias = nullptr;  // device [Hv]
    const float* norm_w = nullptr;   // device [Dv]
};

#ifdef STRATA_Q4_LITE

bool qwen4_xe2_w3_compiled() noexcept;
bool qwen4_xe2_w3_supported(void* stream) noexcept;

bool qwen4_xe2_w3_moe_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_gdn_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_gdn_decode_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_gdn_prefill_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_iq_dpas_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_gemm_jobs_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_rmsnorm_q81_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_kvpack_enabled(void* stream) noexcept;
bool qwen4_xe2_w3_l0_replay_enabled(void* stream) noexcept;

/// Print one-line startup feature banner (QWEN4_SYCL_ACTIVE_FEATURES ...) and runtime dispatch hit counters.
void qwen4_xe2_w3_print_startup_features(void* stream) noexcept;
void qwen4_xe2_w3_print_dispatch_stats() noexcept;

/// True if Wave-3 single-launch raw-GGUF grouped MoE handles this (gu_type, d_type) pair on Qwen4 shapes.
bool qwen4_xe2_w3_moe_pair_supported(int gu_type, int d_type) noexcept;

/// Pre-allocate all Wave-3 MoE device tables, expert pointer tables, and workspace OUTSIDE graph capture.
/// Safe to call repeatedly; returns true when ready for zero-allocation replay inside graph capture.
bool qwen4_xe2_w3_prewarm_moe(int n_layers, int n_expert, int top_k, int n_embd, int n_ff, int max_t,
                              const Qwen4W3MoeLayerDesc* layers, const int32_t* h_res,
                              const uint8_t* cache_base, const uint64_t* slot_off, int64_t blob_stride,
                              void* stream) noexcept;

/// Re-upload expert device pointers if any resident slot moved (e.g. after refresh_ar() returns to 100% resident
/// or after BankedSlabs regrow changes slab base addresses when force=true).
void qwen4_xe2_w3_refresh_moe_slots(const int32_t* h_res, const uint8_t* cache_base,
                                    const uint64_t* slot_off, int64_t blob_stride, void* stream,
                                    bool force = false) noexcept;

/// True if Wave-3 MoE is prewarmed and ready for this layer/shape (O(1) query for skipping redundant router/plan).
bool qwen4_xe2_w3_layer_ready(int layer, int gu_type, int d_type, int n_tok, int n_embd, int n_ff,
                              int n_expert, int top_k, void* stream) noexcept;

/// Release prewarmed Wave-3 MoE buffers (call before queue teardown).
void qwen4_xe2_w3_release() noexcept;

/// Execute a full all-resident Qwen4 MoE layer in Wave-3 fused launches:
///   quantize2 -> router<Given> -> moe3<FmtRaw, FmtDownRaw> -> [optional shared_join_event barrier] -> add_shared
/// Writes `[n][n_embd]` FP32 directly into `out_bo` (= routed_weighted_sum + shared [+ optional sh_gate]).
/// Returns false cleanly if any precondition is not met (caller falls through to existing SYCL path).
bool qwen4_xe2_w3_try_moe_layer(int layer, int gu_type, int d_type, int n_tok, int n_embd, int n_ff,
                                int n_expert, int top_k, const float* router_logits, const float* xm,
                                const float* shared_out, const float* shared_gate, float* out_bo,
                                void* stream, void* shared_join_event = nullptr) noexcept;

/// Fast Wave-3 shared-unpack raw-GGUF IQ2/IQ3 matrix product (`y[M][N] = W_raw * x[M][K]`).
/// Supports IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ2_XXS (16) with M >= 64, K % 256 == 0.
bool qwen4_xe2_w3_try_iq_gemm(int quant_type, const uint8_t* w_raw, const float* x_f32, float* y_f32,
                              int M, int N, int K, void* stream) noexcept;

/// Same as above taking FP16 activations (`x_f16[M][K]`) directly from prefill `Gemm::native()`.
bool qwen4_xe2_w3_try_iq_gemm_f16(int quant_type, const uint8_t* w_raw, const uint16_t* x_f16, float* y_f32,
                                  int M, int N, int K, void* stream) noexcept;

/// 1-pass fused residual add + RMSNorm + GGUF Q8_1 (36 B/32) quantization.
/// Updates `x` in place (`x += add0` when `add0 != nullptr`), optionally writes FP32 normalized rows to `v_out`,
/// and writes 36-byte Q8_1 blocks to `q8_1_out`.
bool qwen4_xe2_w3_try_rmsnorm_q8_1(float* x_inout, const float* add0, const float* weight,
                                   float* v_out, void* q8_1_out, int M, int K, float eps,
                                   void* stream) noexcept;

/// Batched narrow-N raw-GGUF GEMV (`y_i[M][N_i] = W_i * x[M][K]`) via `xe2::gemm2_jobs` (1 launch for all jobs).
/// Graph-capture-safe: caches descriptor arrays on a dedicated setup queue so recording queues never block.
bool qwen4_xe2_w3_try_gemm_jobs(int quant_type, const Qwen4W3GemmJob* jobs, int n_jobs,
                                const float* x_f32, int M, int K, void* stream) noexcept;

/// Pre-upload double-precision NeoX RoPE fine/coarse tables for `xe2::kvpack` outside graph capture.
bool qwen4_xe2_w3_prewarm_kvpack(int n_rot, double rope_base, int max_ctx, void* stream) noexcept;

/// 1-launch fused Q split + per-head RMSNorm + NeoX-RoPE (`q_in[M][H][q_head] -> q_out[M][H][Dk]`) via `xe2::kvpack`.
/// Graph-capture-safe (uses prewarmed RoPE tables and device per-token `pos_dev[M]`).
bool qwen4_xe2_w3_try_kvpack_q(const float* q_in, int q_tok, int q_head, const float* qw,
                               float* q_out, int M, int H, int Dk, int n_rot, float eps,
                               const int32_t* pos_dev, void* stream) noexcept;

/// Check whether Level-Zero recorded command-list replay (`xe2::Replay`) is usable on this queue.
/// NOTE: Disabled on Windows WDDM (uses SYCL `command_graph` instead; raw L0 ImmediateAppendExp hangs WDDM).
bool qwen4_xe2_w3_replay_supported(void* stream, bool may_change, std::string* why = nullptr) noexcept;

// --- Wave-3 Gated DeltaNet (`xe2_gdn`) for Qwen4-35B-A3B (`Hk=16, Hv=32, Dv=128, gate_sigmoid=true, key_mod=true`) ---

/// Pre-allocate Wave-3 GDN decode state rings, transposed [4][C] taps, and positive gain = -ssm_a OUTSIDE graph capture.
bool qwen4_xe2_w3_prewarm_gdn(int n_gdn_layers, int Hk, int Hv, int Dv, int max_t,
                              const Qwen4W3GdnLayerDesc* layers, void* stream) noexcept;

/// Ensure Wave-3 decode GDN state rings match Strata's flat `ss.gdn_state` (O(1) no-op when already synced).
void qwen4_xe2_w3_gdn_ensure_synced(float* ss_gdn_state, int64_t gdn_ord0, uint64_t gdn_floats,
                                    int64_t pos0, void* stream) noexcept;

/// Advance the synced position tracker after a commit (or 1-token self-commit).
void qwen4_xe2_w3_gdn_note_commit(int64_t new_pos) noexcept;

/// Flush Wave-3 decode GDN state rings back to Strata's flat `ss.gdn_state` (before multi-turn prefill or snapshot).
void qwen4_xe2_w3_gdn_flush_to_flat(float* ss_gdn_state, int64_t gdn_ord0, uint64_t gdn_floats,
                                    void* stream) noexcept;

/// Invalidate Wave-3 decode GDN ring cache after external writes to `ss.gdn_state` (prefill, reset, or checkpoint restore).
void qwen4_xe2_w3_gdn_invalidate() noexcept;

/// Graph-capture-safe 1-launch fused Qwen4 GDN decode/verify (`raw a,b` + `xe2::gdn_step<Act::Q8_0>(Out3::Q8_1)`).
/// Writes Q8_1 blocks directly into `xq_out` (and FP32 scratch into `y_scratch`).
bool qwen4_xe2_w3_try_gdn_decode(int gdn_idx, int n_tok, int n_embd, int Hk, int Hv, int Dv,
                                 const float* xm, const uint16_t* wa_bf16, const uint16_t* wb_bf16,
                                 const float* qkv, const float* z, float eps, bool self_commit,
                                 float* y_scratch, void* xq_out, void* stream) noexcept;

/// Graph-capture-safe single-launch commit of `commit_dev[0]` accepted draft tokens across all Wave-3 GDN layers.
bool qwen4_xe2_w3_gdn_commit_all(const int32_t* commit_dev, void* stream) noexcept;

/// Compact-WY BF16-split XMX GDN prefill (`xe2::gdn_prefill`) operating directly on Strata's flat
/// `state_flat` (`[128][Hv][128]`) + `conv_flat` (`[C][3]`) and writing `[T][ld_y]` FP16 into `y_h`.
bool qwen4_xe2_w3_try_gdn_prefill(int gdn_idx, int Hk, int Hv, int Dv, int T,
                                  float* state_flat, float* conv_flat,
                                  const float* qkv, const float* ab, const float* z,
                                  const float* conv_w, const float* dt_bias, const float* ssm_a,
                                  const float* norm_w, uint16_t* y_h, int ld_y, float eps,
                                  void* stream) noexcept;

// --- Wave-4 Fused LM-Head + Argmax (`xe2_fused_head_sample`, Q6_K / Q5_K / Q8_0 / RawQ4_K) ---
bool qwen4_xe2_w4_head_enabled(void* stream) noexcept;
bool qwen4_xe2_w4_prewarm_head_host(int quant_type, const void* host_gguf, const void* dev_weights,
                                    int V, int K, int max_t, void* stream) noexcept;
void qwen4_xe2_w4_rebind_head_key(const void* old_dev_weights, const void* new_dev_weights) noexcept;
bool qwen4_xe2_w4_head_ready(int quant_type, const void* dev_weights, int V, int K, int M, void* stream) noexcept;
bool qwen4_xe2_w4_try_head_argmax(const float* x_f32, int M, int32_t* out_ids, void* stream) noexcept;
bool qwen4_xe2_w4_try_head_logits(const float* x_f32, int M, float* logits_out, void* stream) noexcept;

// --- Wave-4 Single-Launch Prompt MoE (`xe2_prompt_moe_gemm`, GRF128, 0 B spills) ---
bool qwen4_xe2_w4_moep_enabled(void* stream) noexcept;
bool qwen4_xe2_w4_moep_pair_supported(int gu_type, int d_type) noexcept;
bool qwen4_xe2_w4_try_prompt_moe(int gu_type, int d_type, const uint8_t* const* expert_blobs,
                                 size_t up_off, size_t down_off, int n_expert, int top_k,
                                 int n_embd, int n_ff, int T, const float* router_logits,
                                 const float* mixed_x, const float* shared_out,
                                 const float* shared_gate, float* out_bo, void* stream) noexcept;

// --- Wave-4 Zero-Stall Partial-VRAM Expert Stream (`xe2_expert_stream`, GRF128, 0 B spills) ---
bool qwen4_xe2_w4_stream_enabled(void* stream) noexcept;
bool qwen4_xe2_w4_prewarm_stream(int n_layers, int n_expert, int top_k, int n_embd, int n_ff, int max_t,
                                 const Qwen4W3MoeLayerDesc* layers, const int32_t* h_res,
                                 const uint8_t* cache_base, const uint64_t* slot_off, int64_t blob_stride,
                                 const uint8_t* const* host_aliases, void* stream) noexcept;
void qwen4_xe2_w4_stream_refresh_slots(const int32_t* h_res, const uint8_t* cache_base,
                                       const uint64_t* slot_off, int64_t blob_stride, void* stream,
                                       bool force = false) noexcept;
bool qwen4_xe2_w4_stream_ready(void* stream) noexcept;
bool qwen4_xe2_w4_try_stream_moe_layer(int layer, int gu_type, int d_type, int n_tok, int n_embd, int n_ff,
                                       int n_expert, int top_k, const float* router_logits, const float* xm,
                                       const float* shared_out, const float* shared_gate, float* out_bo,
                                       void* stream, void* shared_join_event = nullptr) noexcept;
void qwen4_xe2_w4_stream_note_step(int n_tok, void* stream) noexcept;

#else  // !STRATA_Q4_LITE — zero-touch inline no-ops for flash_next and all other geometries

inline bool qwen4_xe2_w3_compiled() noexcept { return false; }
inline bool qwen4_xe2_w3_supported(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_moe_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_gdn_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_gdn_decode_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_gdn_prefill_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_iq_dpas_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_gemm_jobs_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_rmsnorm_q81_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_kvpack_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w3_l0_replay_enabled(void*) noexcept { return false; }
inline void qwen4_xe2_w3_print_startup_features(void*) noexcept {}
inline void qwen4_xe2_w3_print_dispatch_stats() noexcept {}
inline bool qwen4_xe2_w3_moe_pair_supported(int, int) noexcept { return false; }
inline bool qwen4_xe2_w3_prewarm_moe(int, int, int, int, int, int, const Qwen4W3MoeLayerDesc*,
                                     const int32_t*, const uint8_t*, const uint64_t*, int64_t,
                                     void*) noexcept { return false; }
inline void qwen4_xe2_w3_refresh_moe_slots(const int32_t*, const uint8_t*, const uint64_t*, int64_t,
                                           void*, bool = false) noexcept {}
inline bool qwen4_xe2_w3_layer_ready(int, int, int, int, int, int, int, int, void*) noexcept { return false; }
inline void qwen4_xe2_w3_release() noexcept {}
inline bool qwen4_xe2_w3_try_moe_layer(int, int, int, int, int, int, int, int, const float*,
                                       const float*, const float*, const float*, float*, void*,
                                       void* = nullptr) noexcept { return false; }
inline bool qwen4_xe2_w3_try_iq_gemm(int, const uint8_t*, const float*, float*, int, int, int,
                                     void*) noexcept { return false; }
inline bool qwen4_xe2_w3_try_iq_gemm_f16(int, const uint8_t*, const uint16_t*, float*, int, int, int,
                                         void*) noexcept { return false; }
inline bool qwen4_xe2_w3_try_rmsnorm_q8_1(float*, const float*, const float*, float*, void*, int, int, float,
                                          void*) noexcept { return false; }
inline bool qwen4_xe2_w3_try_gemm_jobs(int, const Qwen4W3GemmJob*, int, const float*, int, int,
                                       void*) noexcept { return false; }
inline bool qwen4_xe2_w3_prewarm_kvpack(int, double, int, void*) noexcept { return false; }
inline bool qwen4_xe2_w3_try_kvpack_q(const float*, int, int, const float*, float*, int, int, int, int, float,
                                      const int32_t*, void*) noexcept { return false; }
inline bool qwen4_xe2_w3_replay_supported(void*, bool, std::string* why = nullptr) noexcept {
    if (why) *why = "Wave-3/Wave-4 Xe2 kernels fenced to q4_lite";
    return false;
}
inline bool qwen4_xe2_w3_prewarm_gdn(int, int, int, int, int, const Qwen4W3GdnLayerDesc*,
                                     void*) noexcept { return false; }
inline void qwen4_xe2_w3_gdn_ensure_synced(float*, int64_t, uint64_t, int64_t, void*) noexcept {}
inline void qwen4_xe2_w3_gdn_note_commit(int64_t) noexcept {}
inline void qwen4_xe2_w3_gdn_flush_to_flat(float*, int64_t, uint64_t, void*) noexcept {}
inline void qwen4_xe2_w3_gdn_invalidate() noexcept {}
inline bool qwen4_xe2_w3_try_gdn_decode(int, int, int, int, int, int, const float*, const uint16_t*,
                                        const uint16_t*, const float*, const float*, float, bool, float*,
                                        void*, void*) noexcept { return false; }
inline bool qwen4_xe2_w3_gdn_commit_all(const int32_t*, void*) noexcept { return false; }
inline bool qwen4_xe2_w3_try_gdn_prefill(int, int, int, int, int, float*, float*, const float*, const float*,
                                         const float*, const float*, const float*, const float*, const float*,
                                         uint16_t*, int, float, void*) noexcept { return false; }
inline bool qwen4_xe2_w4_head_enabled(void*) noexcept { return false; }
inline bool qwen4_xe2_w4_prewarm_head_host(int, const void*, const void*, int, int, int, void*) noexcept { return false; }
inline void qwen4_xe2_w4_rebind_head_key(const void*, const void*) noexcept {}
inline bool qwen4_xe2_w4_head_ready(int, const void*, int, int, int, void*) noexcept { return false; }
inline bool qwen4_xe2_w4_try_head_argmax(const float*, int, int32_t*, void*) noexcept { return false; }
inline bool qwen4_xe2_w4_try_head_logits(const float*, int, float*, void*) noexcept { return false; }

#endif  // STRATA_Q4_LITE

}  // namespace strata::kernels
