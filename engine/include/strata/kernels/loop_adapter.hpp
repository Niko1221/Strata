// include/strata/kernels/loop_adapter.hpp - Looped Qwen3.8-Flash-Next (qwen4_exp) recurrent core adapter.
// Ported from Tamanekokko/Strata-AMD-Maxxing (commit 6ae861e) & alesha-pro/Strata (feat/looped-qwen4exp, MIT License),
// extended with CUDA float4 vectorized + shared-memory + cooperative multi-rank tiled kernels and
// RH-conditional ShinkaEvolve schedule optimization (strata/math/qwen38_loop_rh.hpp).
//
// Opt-in (--loop-adapter <ckpt.safetensors> [--loop-passes N]): when unloaded, zero overhead and byte-identical
// to stock Strata. When loaded, executes T passes over core layers [core_start, core_end) with:
//   * Anchor-grounded 4-stream HCWorkspaceEntry (FP32 grouped RMSNorm + RMS-matched interpolation + low-rank gate)
//   * Per-step 4-stream HCCrossPassMixer (FP32 grouped RMSNorm + low-rank delta + delta_kappa scaling)
//   * Pre-folded per-pass core LoRAs (GDN qkv/z/a/b/out, QSA q/k/v/o, MoE router gate, shared expert gate/up/down)
//   * Coda LoRAs on layers [core_end, core_end + coda_lora_layers)
//   * Distinct GDN and QSA recurrent/KV state slots per pass p = 1..T-1 while sharing 100% of base weights & RAM experts.
#pragma once

#include "strata/math/qwen38_loop_rh.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

enum class LoopTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kCount = 13,
};

struct LoopLoraPair {
    const float* a = nullptr;      ///< device [rank, in_dim] FP32 row-major
    const float* b_eff = nullptr;  ///< device [out_dim, rank] FP32 row-major (alpha/rank * pass_gate pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoopStep {
    int64_t layer = 0;                 ///< physical layer 0..n_layers-1 (base weights & routed experts)
    int pass = 0;                      ///< 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;                ///< 0..(core_end-core_start-1) on pass >= 1, else -1
    int64_t gdn_slot = -1;             ///< GDN state ordinal (allocated in SessionState::gdn_state)
    int64_t qsa_slot = -1;             ///< QSA state ordinal (allocated in SessionState::qsa_states)
    bool save_anchor_before = false;   ///< true before core_start on pass 0 when stage starts at core_start
    bool save_anchor_after = false;    ///< true after prelude end (layer == core_start - 1)
    bool save_mprev_after = false;     ///< true after core_end - 1 on every pass
    bool run_workspace_entry = false;  ///< true before core_step == 0 on pass >= 1
    bool run_cross_pass_mixer = false; ///< true before every core_step on pass >= 1
    bool materialize_after = false;    ///< true if R must be materialized at end of this step
    bool pending_before = false;       ///< true if previous step left a deferred FFN write
};

struct LoopAdapter {
    bool is_loaded = false;
    int num_passes = 1;            ///< T (1 = off, 2+ = looped)
    int core_start = 16;           ///< inclusive
    int core_end = 32;             ///< exclusive
    int coda_lora_layers = 8;      ///< layers [core_end, core_end + coda_lora_layers)
    int t_max = 3;                 ///< checkpoint trained T_max (for slot clamping)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    int64_t n_layers = 48;
    int64_t n_embd = 2560;
    int64_t hc = 4;
    int64_t hc_dim = 10240;
    int entry_rank = 128;
    int mixer_rank = 128;
    int total_lora_hooks = 0;
    std::string mode = "gated_workspace";
    std::string ckpt_path;

    bool loaded() const { return is_loaded && num_passes >= 2; }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }

    /// Lookup pre-folded LoRA for `(pass, physical_layer, target)`. Returns null if absent.
    const LoopLoraPair* lora(int pass, int64_t layer, LoopTarget target) const;

    /// True if any LoRA is attached for `(pass, physical_layer)` on the given target.
    bool has_lora(int pass, int64_t layer, LoopTarget target) const { return lora(pass, layer, target) != nullptr; }

    /// True if any GDN LoRA (qkv/z/a/b/out) is active on `(pass, layer)`.
    bool has_gdn_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kGdnQkv) || has_lora(pass, layer, LoopTarget::kGdnZ) ||
               has_lora(pass, layer, LoopTarget::kGdnA) || has_lora(pass, layer, LoopTarget::kGdnB) ||
               has_lora(pass, layer, LoopTarget::kGdnOut);
    }

    /// True if any shared-expert LoRA (gate/up/down) is active on `(pass, layer)`.
    bool has_sh_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kShGate) || has_lora(pass, layer, LoopTarget::kShUp) ||
               has_lora(pass, layer, LoopTarget::kShDown);
    }
};

/// Global loaded loop adapter (unloaded by default).
const LoopAdapter& loop_adapter();

/// Get/set active CUDA kernel schedule genome (also initialized from STRATA_LOOP_CUDA_CFG).
const strata::math::LoopCudaKernelConfig& loop_adapter_cuda_config();
void loop_adapter_set_cuda_config(const strata::math::LoopCudaKernelConfig& cfg);

/// Load adapter checkpoint (`.safetensors` + optional sibling `.json`), pre-fold all pass gates for
/// `num_passes`, and upload FP32 weights + tiny fixed scratch buffers to the current CUDA device.
bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err, bool cd_thinking = false,
                       int32_t think_start_id = 248068, int32_t think_end_id = 248069);

/// Replicate the loaded loop adapter onto the current CUDA device (for `--layer-split` multi-GPU stages).
/// No-op if unloaded or already present on the current device.
bool loop_adapter_replicate(std::string& err);

/// Free GPU memory held by the global loop adapter (safe to call on shutdown).
void loop_adapter_free();

/// Number of extra GDN / QSA state slots needed for `[layer_lo, layer_hi)` when loop adapter is loaded.
int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);
int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);

/// Build the ordered execution schedule for `[layer_lo, layer_hi)`.
/// When unloaded, returns `[layer_lo, ..., layer_hi - 1]` with `pass = 0` and standard state ordinals.
std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                              bool bypass = false);

/// Anchor-grounded 4-stream HCWorkspaceEntry for `pass_idx = pass - 1` (`0 .. T-2`).
/// `anchor`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `m_prev`).
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream);

/// 4-stream HCCrossPassMixer for `pass_idx = pass - 1`, `core_step = 0 .. core_len - 1`.
/// `x`, `m_prev`, `R_out` are `[n_tok, hc_dim]` contiguous FP32 on device (`R_out` may alias `x`).
void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream);

/// Add LoRA delta `y += (x @ A^T) @ B_eff^T` for `n_tok` rows with arbitrary input/output row strides.
/// No-op if no LoRA is registered for `(pass, layer, target)`.
void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream);

/// Same as `loop_lora_add`, reading IEEE FP16 (`uint16_t`) activations `x_f16` (used by prefill GEMM path).
void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream);

/// Batched GDN alpha/beta epilogue for `n_tok` rows:
///   gate_out[t, h] = softplus(alpha[t, h] + dt[h]) * ssm_a[h]
///   beta_out[t, h] = sigmoid(beta[t, h])
void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream);

/// Optional ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]` when `omega != 0.0f`.
void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

}  // namespace strata::kernels
