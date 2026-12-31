#pragma once
// Cleanroom Blackwell (sm_120a) Wave-2 dispatch seam for hy4flash_gguf.
// Built into a dedicated 120a-only static library when Blackwell architectures are enabled;
// compiles to zero-overhead inline stubs on pre-Blackwell / HIP builds.

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Pure architecture gate for the discrete Blackwell sm_120a Wave-2 backend.
/// Accepts ONLY discrete sm_120 (RTX 50xx / RTX PRO 6000); strictly excludes DGX Spark GB10
/// (sm_121, minor != 0, or integrated UMA) so GB10 never uses discrete BW_BIG (RTX 5090) tables
/// or attempts to launch sm_120a-only cubins when sm_121a is omitted.
inline constexpr bool sm120_device_supported(int cc_major, int cc_minor, bool integrated) noexcept {
    return cc_major == 12 && cc_minor == 0 && !integrated;
}

#if defined(STRATA_HY4_FLASH_HAVE_SM120) && STRATA_HY4_FLASH_HAVE_SM120

/// True when running on a discrete Blackwell sm_120 GPU (cc == 12.0, !integrated) and STRATA_HY4_FLASH_SM120 != 0.
bool sm120_enabled() noexcept;
/// Sub-gates:
///   - sm120_dense_enabled(): default ON when sm120_enabled() (set STRATA_HY4_FLASH_SM120_DENSE=0 to disable).
///   - sm120_moe_enabled(): opt-in (STRATA_HY4_FLASH_SM120_MOE=1) pending RTX 5090 A/B verification.
///   - sm120_moe_gu_enabled(): contiguous [gate; up] MoE plane (STRATA_HY4_FLASH_SM120_MOE_GU=1, requires sm120_moe).
///   - sm120_kv_fp8_enabled(): default ON on Blackwell for --kv fp8 (set STRATA_HY4_FLASH_SM120_KV_FP8=0 for fallback).
///   - sm120_kv_q8_enabled(): opt-in planar Q8_0 MLA attention (STRATA_HY4_FLASH_SM120_KV_Q8=1).
///   - sm120_prefill_enabled(): opt-in Task 14b TMA prefill GEMM (STRATA_HY4_FLASH_SM120_PREFILL=1).
///   - sm120_overlap_enabled(): opt-in Task 15 OverlappedMoe partial residency (STRATA_HY4_FLASH_SM120_OVERLAP=1).
///   - sm120_allreduce_enabled(): opt-in Task 20 dual-Blackwell fused AllReduce (STRATA_HY4_FLASH_SM120_ALLREDUCE=1).
bool sm120_dense_enabled() noexcept;
bool sm120_q1_0_enabled() noexcept;
bool sm120_moe_enabled() noexcept;
bool sm120_moe_gu_enabled() noexcept;
bool sm120_kv_fp8_enabled() noexcept;
bool sm120_kv_q8_enabled() noexcept;
bool sm120_prefill_enabled() noexcept;
bool sm120_overlap_enabled() noexcept;
bool sm120_allreduce_enabled() noexcept;

/// Pre-initialize per-device Wave-2 state, codebooks, v2 tables, and scratch buffers (call before graph capture).
void sm120_prepare_device();

/// Verify Task 22 v2 tuning table adapter lookups on the active Blackwell card (returns hit count).
int sm120_v2_table_self_test();

/// Dense BF16 GEMV (e.g. LM head [120832, 3072], BF16 trunk) via dense_sm120 (ActF32) + Task 22 v2 tables.
bool sm120_bf16_gemv(const float* x, const std::uint16_t* w, float* y,
                     int n_in, int n_out, int ncols, void* stream);

/// Dense Q8_0 / Q6_K / IQ4_XS GEMV from own::act_format decode images via dense_sm120 (ActQ81) + v2 tables.
bool sm120_dense_q8_act(int type, const void* w, const void* x_own_q8, float* y,
                        int n_in, int n_out, int ncols, void* stream);

/// Dense Q8_0 GEMV from FP32 activations via dense_sm120 (ActF32) + v2 tables.
bool sm120_dense_q8_f32(const void* w, const float* x, float* y,
                        int n_in, int n_out, int ncols, void* stream);

/// Dense F32 GEMV (e.g. MoE router [512, 3072]) via dense_sm120 (ActF32) + v2 tables.
bool sm120_dense_f32(const float* w, const float* x, float* y,
                     int n_in, int n_out, int ncols, void* stream);

/// Dedicated Blackwell sm_120a / sm_121a software-pipelined Q1_0 decode GEMV (single, grouped, pair, window)
/// with separate BW_BIG / BW_SMALL / GB10 configs, 0-ULP bit-exact with decode_mv.cu & CPU own_rows.
bool sm120_q1_0_mv(const void* w0, std::size_t ws0, const void* w1, std::size_t ws1,
                   const std::int32_t* idx, const void* x_own_q8, std::size_t xs,
                   float* y0, float* y1, int n_in, int n_out, int ncols, int n_group,
                   int mode, int nc_max, int grid_cap, int rows_override, void* stream);

/// Routed MoE grouped GEMV (IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS via iq_sm120; Q4_K via q4_sm120;
/// Q6_K/Q8_0 via dense_sm120) from own::act_format decode images (supports w_index[g] < 0 skips).
bool sm120_moe_grouped(int type, const void* weights, std::size_t w_stride,
                       const void* x_own_q8, std::size_t x_stride, float* y,
                       int n_in, int n_out, int n_group, const std::int32_t* w_index,
                       void* stream);

/// Contiguous [gate; up] routed MoE GEMV + clamped SwiGLU -> own::act_format (for sm120_moe_gu).
/// `y_gu_scratch` holds at least `n_group * 2 * expert_ff` floats; `y_q8_ff` holds `n_group * act_size(expert_ff, 1)`.
bool sm120_moe_gate_up_swiglu(int type, const void* weights_gu, std::size_t gu_stride,
                              const void* x_own_q8, std::size_t x_stride,
                              float* y_gu_scratch, void* y_q8_ff,
                              int n_in, int expert_ff, int n_group, float clamp,
                              const std::int32_t* w_index, bool masked, void* stream);

/// Task 18: Blackwell FP8 E4M3 MLA attention (kv_fp8_sm120.cuh) with exact Hy4.1 per-head sinks & sparse_idx.
/// Writes latent [n_head, n_tok, 512] in FP32.
bool sm120_mla_attention_fp8(const float* q_absorbed, const float* q_pe,
                             const std::uint8_t* kv_codes, const float* kv_scales,
                             const float* sinks, int n_head, int n_tok, int n_kv,
                             int causal_window, float kq_scale,
                             const std::int32_t* d_n_kv, const std::int32_t* sel_list, int n_sel,
                             float* latent_out, void* stream);

/// Task 18c: Blackwell planar Q8_0 MLA attention (kv_fp16_q8_sm120.cuh) with exact Hy4.1 per-head sinks & sparse_idx.
/// Writes latent [n_head, n_tok, 512] in FP32.
bool sm120_mla_attention_q8_planar(const float* q_absorbed, const float* q_pe,
                                   const std::int8_t* q8_codes, const void* q8_scales_f16,
                                   const float* sinks, int n_head, int n_tok, int n_kv,
                                   int causal_window, float kq_scale,
                                   const std::int32_t* d_n_kv, const std::int32_t* sel_list, int n_sel,
                                   float* latent_out, void* stream);

/// Task 14b: Blackwell TMA INT8 Tensor-Core prefill GEMM (prefill_sm120.cuh) for Hy4.1 routed experts.
/// `is_gate_up`: true => [N=3072, K=1536] contiguous [gate; up]; false => [N=1536, K=1536] down.
/// `x_f32` is [M, K] FP32 rows (quantized internally to sm120::ActQ81); `w_ptr` is one expert matrix (16-B aligned).
bool sm120_prefill_single_expert(int type, bool is_gate_up, const void* w_ptr,
                                 const float* x_f32, float* y_f32, int M, void* stream);

/// Task 15: Blackwell OverlappedMoe partial-residency handle (expert_overlap_sm120.cuh).
struct Sm120OverlapMoe {
    struct Impl;
    Impl* impl = nullptr;

    Sm120OverlapMoe() = default;
    ~Sm120OverlapMoe();
    Sm120OverlapMoe(const Sm120OverlapMoe&) = delete;
    Sm120OverlapMoe& operator=(const Sm120OverlapMoe&) = delete;

    bool init(int n_layers, int up_type, int down_type, float routed_scale,
              const void* pinned_probe, std::size_t probe_bytes, void* stream);
    bool set_tables(void* stream, const std::uint8_t* const* resident, const std::uint8_t* const* host);
    void set_bias(const float* bias_all_layers);
    bool begin(void* stream);
    bool layer(void* stream, int layer_idx, const float* logits, const void* x_own_q8, float* out);
    bool launch_step(void* graph_exec, void* stream);
    bool healthy() const;
    void destroy();
};

/// Task 20: Blackwell dual-GPU fused AllReduce + RMSNorm + Q8_1 handle (allreduce_sm120.cuh).
struct Sm120AllReduce {
    struct Impl;
    Impl* impl = nullptr;

    Sm120AllReduce() = default;
    ~Sm120AllReduce();
    Sm120AllReduce(const Sm120AllReduce&) = delete;
    Sm120AllReduce& operator=(const Sm120AllReduce&) = delete;

    bool init(int dev0, int dev1, int max_rows = 8, bool try_peer = true);
    bool reset();
    /// Runs fused AllReduce + residual add + RMSNorm + Q8_1 on rank `rank` (0 or 1).
    /// `out_own_q8` (optional): if non-null, writes own::act_format [M, D]; `hidden` (optional) receives residual + p0 + p1.
    bool launch(int rank, const float* part, const float* residual, const float* gamma,
                float* hidden, void* out_own_q8, int M, int D, float eps, void* stream, bool pdl = false);
    /// Local path (both halves already on the current GPU): add + RMSNorm + Q8_1.
    bool launch_local(const float* part0, const float* part1, const float* residual, const float* gamma,
                      float* hidden, void* out_own_q8, int M, int D, float eps, void* stream, bool pdl = false);
    bool status_ok() const;
    bool using_peer() const;
    void destroy();
};

#else

inline bool sm120_enabled() noexcept { return false; }
inline bool sm120_dense_enabled() noexcept { return false; }
inline bool sm120_q1_0_enabled() noexcept { return false; }
inline bool sm120_moe_enabled() noexcept { return false; }
inline bool sm120_moe_gu_enabled() noexcept { return false; }
inline bool sm120_kv_fp8_enabled() noexcept { return false; }
inline bool sm120_kv_q8_enabled() noexcept { return false; }
inline bool sm120_prefill_enabled() noexcept { return false; }
inline bool sm120_overlap_enabled() noexcept { return false; }
inline bool sm120_allreduce_enabled() noexcept { return false; }
inline void sm120_prepare_device() {}
inline int sm120_v2_table_self_test() { return 0; }
inline bool sm120_bf16_gemv(const float*, const std::uint16_t*, float*, int, int, int, void*) { return false; }
inline bool sm120_dense_q8_act(int, const void*, const void*, float*, int, int, int, void*) { return false; }
inline bool sm120_dense_q8_f32(const void*, const float*, float*, int, int, int, void*) { return false; }
inline bool sm120_dense_f32(const float*, const float*, float*, int, int, int, void*) { return false; }
inline bool sm120_q1_0_mv(const void*, std::size_t, const void*, std::size_t,
                          const std::int32_t*, const void*, std::size_t,
                          float*, float*, int, int, int, int, int, int, int, int, void*) { return false; }
inline bool sm120_moe_grouped(int, const void*, std::size_t, const void*, std::size_t, float*,
                              int, int, int, const std::int32_t*, void*) { return false; }
inline bool sm120_moe_gate_up_swiglu(int, const void*, std::size_t, const void*, std::size_t,
                                     float*, void*, int, int, int, float,
                                     const std::int32_t*, bool, void*) { return false; }
inline bool sm120_mla_attention_fp8(const float*, const float*, const std::uint8_t*, const float*,
                                    const float*, int, int, int, int, float,
                                    const std::int32_t*, const std::int32_t*, int, float*, void*) { return false; }
inline bool sm120_mla_attention_q8_planar(const float*, const float*, const std::int8_t*, const void*,
                                          const float*, int, int, int, int, float,
                                          const std::int32_t*, const std::int32_t*, int, float*, void*) { return false; }
inline bool sm120_prefill_single_expert(int, bool, const void*, const float*, float*, int, void*) { return false; }

struct Sm120OverlapMoe {
    bool init(int, int, int, float, const void*, std::size_t, void*) { return false; }
    bool set_tables(void*, const std::uint8_t* const*, const std::uint8_t* const*) { return false; }
    void set_bias(const float*) {}
    bool begin(void*) { return false; }
    bool layer(void*, int, const float*, const void*, float*) { return false; }
    bool launch_step(void*, void*) { return false; }
    bool healthy() const { return false; }
    void destroy() {}
};

struct Sm120AllReduce {
    bool init(int, int, int = 8, bool = true) { return false; }
    bool reset() { return false; }
    bool launch(int, const float*, const float*, const float*, float*, void*, int, int, float, void*, bool = false) { return false; }
    bool launch_local(const float*, const float*, const float*, const float*, float*, void*, int, int, float, void*, bool = false) { return false; }
    bool status_ok() const { return false; }
    bool using_peer() const { return false; }
    void destroy() {}
};

#endif

}  // namespace strata::hy4_flash::own
