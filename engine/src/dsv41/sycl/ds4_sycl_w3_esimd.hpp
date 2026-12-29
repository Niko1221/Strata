#pragma once
// engine/src/dsv41/sycl/ds4_sycl_w3_esimd.hpp
// Cleanroom Wave-3 Intel Xe2 Battlemage (bmg-g31 Arc Pro B70 / bmg-g21 B580) ESIMD XMX DPAS adapters
// for DeepSeek-V4.1-Flash (`strata-dsv41`):
//   1. One-launch Masked Grouped MoE (`xe2_moe3`) for Q1_0, Q4_K, IQ4_NL, IQ2_XXS/XS/S, IQ3_XXS/S
//      (handles ExpertStore::kSlack natively via separate gate/up/down ptrs + DSV41 clamped SwiGLU + partial VRAM).
//   2. Fast IQ Unpack DPAS (`xe2_iqx` / `xe2_gemm2`) & Verify GEMM (`xe2_verify_gemm_q1_0` + Q4_K / IQ4_NL / IQ2 / IQ3).
//   3. Chunked Prompt Prefill XMX DPAS (`set_gate_up` / `set_down`) for Q1_0, Q4_K, IQ4_NL, IQ2_*, IQ3_*.
//   4. DSV41-exact Fused Router (`xe2_router` with sqrt(softplus), bias_vl, vl_mask, s + 1e-20f, 1.5f scale, NaN fallback).
//   5. Fused Residual + RMSNorm + Q8_0/Q8_1/Q8_K (`xe2_norm3`).
//   6. Level-Zero Recorded Command-List `Replay` + 64B `Mailbox` (`xe2_l0_graph_replay`).
//
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0. GRF128 + 0 B spills.

#include <sycl/sycl.hpp>
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::ds4::sycl_w3 {

// True iff device `dev` is Intel Xe2 Battlemage (bmg-g31 / bmg-g21) and DS4_SYCL_W3 != "0".
bool w3_enabled(int dev);

// 1. One-launch Masked Grouped MoE (`xe2_moe3`) for `win_experts()` (T = 1..16, full or partial VRAM).
//    Handles Q1_0, Q4_K, IQ4_NL, IQ2_XXS/XS/S, IQ3_XXS/S (homogeneous & common mixed gate/up vs down pairs).
//    Opt-in via DS4_SYCL_W3_MOE=1 (or force=true in tests) until real-B70 silicon A/B verifies sync::look LICM fix.
bool w3_win_experts_esimd(sycl::queue& q, int dev, const gguf::x3::WinArgs& a, int tg, int td,
                          bool force = false, uint32_t* gave_up_out = nullptr);

// 2. Wave-3 Verify / Decode GEMM (`xe2_verify_gemm_q1_0` + `xe2_iq_fast_unpack_dpas` + Q4_K / IQ4_NL)
//    and 1-Launch Split-K Narrow GEMV List (`xe2_splitk_narrow_gemv` / `gemm2_jobs` + SYCL command_graph).
//    Takes FP32 activations directly (avoids separate iq_act_quant launch) for contiguous raw GGUF matrices.
bool w3_quant_mv_esimd(sycl::queue& q, int dev, int type,
                       const uint8_t* w, size_t ld,
                       const float* xf, size_t xf_cs,
                       float* y, size_t ycs, const float* bias, float alpha,
                       int N, int K, int ncol);

struct W3MvJobDesc {
    const uint8_t* w = nullptr;
    size_t ld = 0;
    const float* xf = nullptr;
    size_t xf_cs = 0;
    float* y = nullptr;
    size_t ycs = 0;
    const float* bias = nullptr;
    float alpha = 1.0f;
    int N = 0;
    int K = 0;
    int ncol = 1;
};

bool w3_quant_mv_jobs_esimd(sycl::queue& q, int dev, int type,
                            const W3MvJobDesc* jobs, int n_jobs, bool force = false);

// 3. Wave-3 XMX DPAS Chunked Prefill (`set_gate_up` & `set_down`) for Q1_0, Q4_K, IQ4_NL, IQ2_*, IQ3_*.
bool w3_set_gate_up_esimd(sycl::queue& q, int dev, const gguf::iq::SetArgs& a);
bool w3_set_down_esimd(sycl::queue& q, int dev, const gguf::iq::SetArgs& a);

// 4. DSV41-exact Fused Router (`Score::SqrtSoftplus` + bias_vl + vl_mask + sum + 1e-20f + route_scale).
//    Computes logits = gate_w_f32 * x_f32 (or consumes precomputed logits when gate_w_f32 == nullptr),
//    picks top_k of E experts per token, and writes both Moe3 plan and optional (ids, offsets, tokens, weights).
bool w3_router_dsv41_esimd(sycl::queue& q, int dev,
                           const float* gate_w_f32, const float* x_f32,
                           const float* bias, const float* bias_vl, uint32_t vl_mask,
                           int M, int E, int D, int top_k, float route_scale,
                           float* logits_out,
                           int32_t* ids_out, int32_t* offsets_out, int32_t* tokens_out, float* weights_out,
                           uint8_t* plan_out, int moe_H = 2304, int moe_R = 5120);

// Real forward-pass router hook (called by ds4_sycl_engine.dp.cpp::route() -> w3_router_dsv41_esimd).
// Consumes DSV41 logits [T][1024] and writes DSV41 idx/w [T][8] (kPicks = 8).
bool w3_route_tokens_esimd(sycl::queue& q, int dev,
                           const float* logits_1024, const float* bias, const float* bias_vl, uint32_t vl_mask,
                           int T, int E, int top_k, float route_scale,
                           int32_t* idx_out, float* w_out);

// 5. Fused Residual Add + RMSNorm + Q8_0 / Q8_1 / Q8_K quantization (`xe2_norm3`).
//    out_mode: 0 = Batch, 1 = Token, 2 = Q8_0 blocks, 3 = Q8_1 blocks, 4 = Q8_K blocks.
bool w3_residual_rmsnorm_q8_esimd(sycl::queue& q, int dev,
                                  float* x_inplace, const float* add0, float scale0,
                                  const float* weight, float eps, int M, int K,
                                  bool q8_k, float* norm_f32_out, uint8_t* act_out, int out_mode);

// Real forward-pass RMSNorm + cached planar Q8_0 hook (called by ds4_sycl_engine::finish() and consumed by ds4_sycl_gguf::mv()).
bool w3_finish_rmsnorm_q8_esimd(sycl::queue& q, int dev,
                                float* x_inplace, const float* weight, float eps, int M, int K);
bool w3_norm3_try_reuse_q8(sycl::queue& q, int dev, const float* xf, int ncol, int K,
                           const int8_t*& out_q, const float*& out_d);
void w3_norm3_invalidate(int dev, const void* ptr) noexcept;

// 6. SYCL Graph (`sycl::ext::oneapi::experimental::command_graph` + 64B `Mailbox`) replay probe & self-test.
//    Raw Level-Zero `ImmediateAppendExp` is disabled on Windows WDDM (hangs driver 32.0.101.8976 / L0 V2).
bool w3_l0_replay_possible(sycl::queue& q, bool may_change, std::string* why = nullptr);
bool w3_sycl_graph_selftest(sycl::queue& q, int dev, int n_launches,
                            double* eager_us_out, double* graph_us_out, std::string* msg = nullptr);

}  // namespace strata::ds4::sycl_w3
