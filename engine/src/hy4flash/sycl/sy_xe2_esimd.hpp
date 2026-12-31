// SPDX-License-Identifier: MIT
// sy_xe2_esimd.hpp - Wave-2 / Wave-3 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) GRF128 0-spill ESIMD XMX DPAS API
// for Hy4.1-Flash native GGUF formats: Q1_0(41), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8),
// IQ2_XXS(16), IQ2_XS(17), IQ2_S(22), IQ3_XXS(18), IQ3_S(21), IQ4_NL(20), IQ4_XS(23), BF16(30).
// Every kernel targets GRF128 with 0 B register spills; older Arc (acm_g10 / spir64) routes to sy_gguf_portable.h.
#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sy_common.h"

namespace hy4s {
namespace xe2 {

constexpr int kRowPad = 64;
constexpr int kMaxTok = 4;

enum class ActKind : int { Q8_0 = 0, Q8_K = 1 };

// Runtime gate: true on Xe2+ (bmg_g31 / bmg_g21) unless HY4S_NO_XE2_ESIMD=1.
bool esimd_enabled();

// True if `fmt` has a 16-row Xe2 packed tile layout for GRF128 XMX DPAS.
bool pack_supported(int fmt, int K);

// Required device buffer size (64-byte aligned, rows padded to 64) for Xe2 packed weights.
size_t packed_bytes(int fmt, int N, int K);

// Lossless host-side repacking: raw GGUF row-major weights [N, K] -> Xe2 16-row XMX DPAS tiles.
void pack_weights_host(int fmt, const uint8_t* raw_gguf, uint8_t* packed_out, int N, int K);

// Inverse unpack (used by unit self-tests to prove 100% lossless bit round-trip).
void unpack_weights_host(int fmt, const uint8_t* packed_in, uint8_t* raw_gguf_out, int N, int K);

// Activation buffer stride helpers (64-byte aligned).
size_t act_tok_stride(ActKind kind, int K);
size_t act_grp_stride(ActKind kind, int K);
size_t act_grp_bytes(ActKind kind, int M, int K);
ActKind act_kind_for(int fmt);

// 1-pass ESIMD GRF128 FP32 -> Xe2 Q8_0 or Q8_K decode activation layout (M tokens x K).
bool quantize_act_tokens(sycl::queue& q, ActKind kind, const float* x, uint8_t* act_out, int M, int K);

// 1-pass ESIMD GRF128 FP16 -> Xe2 Q8_0 or Q8_K decode activation layout (M tokens x K).
bool quantize_act_tokens_h(sycl::queue& q, ActKind kind, const half* x, uint8_t* act_out, int M, int K);

// 1-pass ESIMD GRF128 FP32 -> Xe2 Q8_0 or Q8_K prefill 8-token group layout (M tokens x K).
bool quantize_act_groups(sycl::queue& q, ActKind kind, const float* x, uint8_t* act_out, int M, int K);

// 1-pass ESIMD GRF128 FP16 -> Xe2 Q8_0 or Q8_K prefill 8-token group layout (M tokens x K).
bool quantize_act_groups_h(sycl::queue& q, ActKind kind, const half* x, uint8_t* act_out, int M, int K);

// 1-pass ESIMD GRF128 Fused RMSNorm + Q8_0/Q8_K Quantize (and optional FP32/FP16 norm output).
bool fused_rmsnorm_quant(sycl::queue& q, ActKind kind, const float* x, const float* w,
                         float* out_f32, half* out_f16, uint8_t* out_act,
                         int M, int K, float eps);

// Xe2 Packed-Tile GRF128 XMX DPAS Decode/Verify GEMV (M = 1..8, chunks into R=1..4; split-K S=4 for small N).
// Supports all 14 packed GGUF formats: Q1_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS.
bool gemv_packed(sycl::queue& q, int fmt, const uint8_t* w_packed, const uint8_t* act_tok,
                 float* y, int M, int N, int K);

// Xe2 Packed-Tile GRF128 XMX DPAS Prefill GEMM (M >= 9, 0 B spills @ GRF128: QFN-class 64x128 PANEL_N=8 L2-swizzled).
bool gemm_packed(sycl::queue& q, int fmt, const uint8_t* w_packed, const uint8_t* act_grp,
                 float* y, int M, int N, int K);

// Exact-FP32 ESIMD GRF128 0-spill Tiled GEMM for FMT_GGUF_F32 weights (`head_weight_projection` [16,3072], `router` [512,3072]).
// Accepts either FP16 `x_f16` or FP32 `x_f32` activations; accumulates in strict IEEE FP32 (0-ULP vs reference).
bool gemm_f32_xe2(sycl::queue& q, const float* w_f32, const half* x_f16, const float* x_f32,
                  float* y, int M, int N, int K);

// Raw-GGUF ESIMD GRF128 XMX DPAS GEMV/Verify (zero repacking needed — operates directly on raw GGUF bytes!):
// Supports: FMT_GGUF_Q4_K (U4xS8 DPAS), FMT_GGUF_Q8_0 (S8xS8 DPAS), FMT_GGUF_BF16 (64-wide vector FMA).
bool gemv_raw_gguf(sycl::queue& q, int fmt, const uint8_t* w_raw, const float* x_f32, const half* x_f16,
                   float* y, int M, int N, int K);

// Raw-GGUF ESIMD GRF128 BF16 Prefill GEMM (M >= 9, XMX DPAS / 64-wide FMA, 0 B spills).
bool gemm_bf16(sycl::queue& q, const uint16_t* w_bf16, const half* x_f16, const float* x_f32,
               float* y, int M, int N, int K);

// Fused MoE job descriptor (64 bytes, single cache-line block_load on Xe2).
struct alignas(64) MoeJob {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int32_t ntok;              // 1..kMaxTok
    int32_t tok[kMaxTok];      // token index [0..M-1]
    float p[kMaxTok];          // router weight
    int32_t pad;
};
static_assert(sizeof(MoeJob) == 64, "xe2::MoeJob must be 64 B");

// Fused MoE Decode/Verify supporting arbitrary mixed gate_fmt, up_fmt, dn_fmt across all 14 packed GGUF formats!
// Fast path (gate_fmt == up_fmt): single fused Gate+Up+SwiGLU+Requant kernel + Down kernel.
// Mixed path (gate_fmt != up_fmt): separate Gate & Up projections into d_gu_tmp[2 * njobs * R * F] + SwiGLU+Requant + Down.
bool moe_decode_fused_mixed(sycl::queue& q, int gate_fmt, int up_fmt, int dn_fmt,
                            const MoeJob* d_jobs, int njobs, int max_ntok,
                            const uint8_t* d_act_gate, const uint8_t* d_act_up,
                            float* d_gu_tmp, uint8_t* d_h_act,
                            float* d_y, int M, int D, int F, float swiglu_clamp = 10.0f);

bool moe_decode_fused(sycl::queue& q, int gu_fmt, int dn_fmt,
                      const MoeJob* d_jobs, int njobs, int max_ntok,
                      const uint8_t* d_act_in, uint8_t* d_h_act,
                      float* d_y, int M, int D, int F, float swiglu_clamp = 10.0f);

// Grouped Prefill MoE descriptor for T >= 16 tokens routed across distinct active experts.
struct alignas(32) GroupedMoeItem {
    const uint8_t* gate;   // Xe2-packed [F, D]
    const uint8_t* up;     // Xe2-packed [F, D]
    const uint8_t* down;   // Xe2-packed [D, F]
    int32_t pbase;         // start offset in packed pair buffer [0..P)
    int32_t ntok;          // tokens routed to this expert
};

// Grouped Prefill MoE supporting arbitrary mixed gate_fmt, up_fmt, dn_fmt across all 14 packed GGUF formats.
// `d_u_buf` ([P, F]) is only required when gate_fmt != up_fmt.
bool moe_prefill_grouped_mixed(sycl::queue& q, int gate_fmt, int up_fmt, int dn_fmt,
                               const GroupedMoeItem* d_items, int nitems, int P,
                               const float* d_z_packed, float* d_h_buf, float* d_u_buf,
                               float* d_y_packed, uint8_t* d_act_scratch, size_t act_scratch_bytes,
                               int D, int F, float swiglu_clamp = 10.0f);

bool moe_prefill_grouped(sycl::queue& q, int gu_fmt, int dn_fmt,
                         const GroupedMoeItem* d_items, int nitems, int P,
                         const float* d_z_packed, float* d_h_buf, float* d_y_packed,
                         uint8_t* d_act_scratch, size_t act_scratch_bytes,
                         int D, int F, float swiglu_clamp = 10.0f);

// Scratch helper for dense linear_auto / GGUF dense calls (managed per-queue, avoids per-call allocs).
// `act_dec` (fixed >= 2 MiB, never reallocated) serves M <= 8 so SYCL command_graph pointers NEVER dangle!
struct DenseScratch {
    uint8_t* act = nullptr;
    size_t act_bytes = 0;
    uint8_t* act_dec = nullptr;
    size_t act_dec_bytes = 0;
    void ensure(sycl::queue& q, size_t need);
    void ensure_dec(sycl::queue& q, size_t need);
    void release(sycl::queue& q);
};

// High-level one-call Xe2 ESIMD GGUF dense linear wrapper:
// Handles activation quantization + decode/verify GEMV or prefill GEMM automatically.
// If `is_packed` is true, `W` is in Xe2 16-row packed layout; else raw GGUF row-major bytes.
bool linear_gguf_xe2(sycl::queue& q, int fmt, const void* W, bool is_packed,
                     int N, int K, const half* X_h, const float* X_f, float* Y, int M,
                     DenseScratch& scratch);

// Host-side dispatch telemetry counters (zero kernel overhead, zero register spills).
struct DispatchStats {
    uint64_t dpas_dense_gemm = 0;
    uint64_t dpas_dense_gemv = 0;
    uint64_t dpas_moe_dec = 0;
    uint64_t dpas_moe_pf = 0;
    uint64_t bf16_mv = 0;
    uint64_t fused_rmsnorm_quant = 0;
    uint64_t swiz64x128_q8 = 0;
    uint64_t swiz64x128_q4 = 0;
    uint64_t f32_esimd_gemm = 0;
    uint64_t dpas_total() const {
        return dpas_dense_gemm + dpas_dense_gemv + dpas_moe_dec + dpas_moe_pf;
    }
};
DispatchStats get_dispatch_stats();
void reset_dispatch_stats();

}  // namespace xe2
}  // namespace hy4s
