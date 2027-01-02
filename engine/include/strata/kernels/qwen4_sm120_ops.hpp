#pragma once
// qwen4_sm120_ops.hpp - Clean A/B-gated bridge from live Qwen4 CUDA kernels to Wave-0
// Blackwell sm_120a headers (`include/strata/cuda/sm120/qwen4_sm120.cuh`).
//
// Strictly gated by `STRATA_SM120_QWEN4_OPS=1` (default OFF until per-format/per-M A/B
// cold-cache benchmarks prove a win over existing sm_120 kernels). Compiled ONLY for
// `sm_120a-real` / `sm_121a-real` on CUDA >= 12.8; non-Blackwell/HIP/SYCL/Metal builds
// link `qwen4_sm120_ops_absent.cpp` with zero overhead.

#include <cstdint>

namespace strata::kernels {

/// True when compiled with Blackwell sm_120a Wave-0 qwen4_sm120.cuh support.
bool qwen4_sm120_ops_compiled() noexcept;

/// True when running on sm_120/sm_121 AND `STRATA_SM120_QWEN4_OPS=1` (opt-in A/B gate).
bool qwen4_sm120_ops_enabled() noexcept;

/// Pre-initialize device table and tiny scratch buffer outside CUDA Graph capture.
void qwen4_sm120_prewarm() noexcept;

/// Try executing a Qwen4 dense Q8_0 projection via `qwen4_sm120.cuh` (M in {1, 4, 8},
/// exact Qwen4 shapes only). `x_q8_1` is interleaved GGUF Q8_1 (`36 B/32`); returns false
/// if shape, M, device, or flag does not qualify so the caller falls through cleanly.
bool qwen4_sm120_try_dense_q8_0(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept;

/// Try executing a Qwen4 dense Q4_K projection via `qwen4_sm120.cuh` (M in {1, 4, 8},
/// exact Qwen4 shapes only).
bool qwen4_sm120_try_dense_q4_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept;

#ifdef STRATA_Q4_LITE
/// Wave-3 sm120_v3 Qwen4 dense projections (Q5_K, Q6_K, IQ4_XS) using isolated sm120_v3/ headers
/// (`q5k_sm120.cuh`, `dense_m_sm120.cuh`, `iqd_sm120.cuh`, `mma16_sm120.cuh`, `chain_settle_sm120.hpp`).
bool qwen4_sm120_try_dense_q5_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept;

bool qwen4_sm120_try_dense_q6_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept;

bool qwen4_sm120_try_dense_iq4_xs(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int n_out, int ncols, void* stream) noexcept;

/// Total Wave-3 sm120_v3 kernel dispatches executed in this process (0-env telemetry proof).
uint64_t qwen4_sm120_v3_total_hits() noexcept;
#endif

/// Try executing a Qwen4 dense BF16 projection via `qwen4_sm120.cuh` (M in {1, 4, 8},
/// exact Qwen4 shapes only).
bool qwen4_sm120_try_dense_bf16(const void* weights, const float* x_f32, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept;

/// Direct benchmark / parity helpers taking native split ActQ81 or ActF32 (no GGUF unpack).
/// `op_id`: 0=gdn_in_proj_qkv(8192x2048), 1=gdn_in_proj_z(4096x2048), 2=gdn_out_proj(2048x4096),
///          3=qsa_attn_q_gated(8192x2048), 4=qsa_attn_kv(512x2048), 5=qsa_attn_o(2048x4096),
///          6=moe_shared_gate_up(1024x2048), 7=moe_shared_down(2048x512), 8=hc_down(256x8192),
///          9=hc_up(8192x256), 10=lm_head(248320x2048).
/// `quant_type`: 8=Q8_0, 12=Q4_K, 30=BF16.
bool qwen4_sm120_bench_dense_f32(int op_id, int quant_type, const void* weights,
                                 const float* x_f32, float* y, int M, void* stream, bool pdl) noexcept;

bool qwen4_sm120_bench_dense_q81(int op_id, int quant_type, const void* weights,
                                 const int8_t* x_q, const void* x_meta, float* y,
                                 int M, void* stream, bool pdl) noexcept;

/// Quantize FP32 [M, K] into split ActQ81 (`q`: M*K int8, `meta`: M*(K/32) Q81Meta = 8 bytes each).
bool qwen4_sm120_quantize_act(const float* x_f32, int8_t* q_out, void* meta_out,
                              int M, int K, void* stream, bool pdl) noexcept;

}  // namespace strata::kernels
