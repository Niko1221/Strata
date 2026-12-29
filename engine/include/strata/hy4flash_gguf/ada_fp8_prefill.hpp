// Clean-room Ada Lovelace sm_89 (RTX 4090 / 4080 / 4070 Ti / 4070 / L40S) Native FP8 E4M3
// Tensor-Core Prefill GEMM & Fused MoE + Golden-36 KLD Promotion Gate + 48 MiB L2 Cache Persistence.
//
// Features:
//   - Native sm_89 PTX mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (and A/B f16.e4m3.e4m3.f16
//     block-32-scaled 660 TFLOPS / 390 TFLOPS path) with hardware cvt.rn.satfinite.e4m3x2.f32!
//   - Native FP8 E4M3 dense prefill for both BF16 (type=30) and Q8_0 (type=8) weights.
//   - Native FP8 E4M3 fused MoE prefill (Gate+Up+SwiGLU+FP8 + Down) across IQ2_XXS, IQ2_S, Q2_K, Q3_K.
//   - Exact Golden-36 KLD & top-1 verification gate (promotes default-ON ONLY if ΔKLD <= 0.0010).
//   - Ada 48 MiB cudaAccessPolicyWindow L2 persistence pin/reset helpers (72 MiB 4090 / 64 MiB 4080 L2).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::ada_fp8 {

/// GGUF quant types supported by Ada FP8 prefill.
constexpr int kTypeQ8_0    = 8;
constexpr int kTypeQ2_K    = 10;
constexpr int kTypeQ3_K    = 11;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeBF16    = 30;
constexpr int kTypeFP8_B32 = 108;  ///< Pre-packed block-32 E4M3 weights + per-32 FP32 scales (for multi-chunk Ada prefill)

/// Strict Golden-36 KLD promotion threshold (Standing Rule 2: quality-gated default-ON).
constexpr double kDefaultMaxPromoteKld = 0.0010;
constexpr double kDefaultMinTop1Match  = 0.99;

/// Ada L2 persistence ceiling (48 MiB on 72 MiB RTX 4090; auto-capped to 2/3 L2 on 4080/4070).
constexpr std::size_t kAdaMaxL2PersistBytes = 48u * 1024u * 1024u;

/// Accumulator mode for sm_89 m16n8k32 FP8 E4M3 Tensor Cores.
enum class AccumMode : int {
    Fp32Accum = 0,  ///< mma.sync.m16n8k32.f32.e4m3.e4m3.f32 (highest KLD fidelity, 330 TF 4090 / 195 TF 4080)
    Fp16Block = 1,  ///< mma.sync.m16n8k32.f16.e4m3.e4m3.f16 per k=32 block -> FP32 outer accum (660 TF 4090 / 390 TF 4080)
};

/// Ada sub-tier separating 4090/L40S (>= 96 SMs, >= 22 GiB) vs 4080/4070 Ti/4070 (< 96 SMs or < 22 GiB).
enum class AdaTier : int {
    NotAda  = 0,
    MidTight = 1,  ///< RTX 4080 (76 SM, 16G, 64M L2) / 4070 Ti / 4070 (46-60 SM, 12G, 36-48M L2)
    High     = 2,  ///< RTX 4090 (128 SM, 24G, 72M L2) / L40S (142 SM, 48G, 96M L2)
};

struct AdaDeviceInfo {
    bool is_sm89 = false;
    bool fp8_mma_supported = false;
    bool l2_persist_supported = false;
    AdaTier tier = AdaTier::NotAda;
    int cc = 0;
    int sm_count = 0;
    std::size_t l2_cache_bytes = 0;
    std::size_t max_persisting_l2_bytes = 0;
    std::size_t recommended_persist_bytes = 0;
    double vram_gib = 0.0;
};

/// Launch descriptor for native sm_89 FP8 E4M3 dense prefill GEMM: Y[M, N] = X[M, K] * W[N, K]^T.
/// Supports BF16 (type=30) and Q8_0 (type=8) weights.
struct DenseFp8Params {
    const void* weights   = nullptr;
    int weight_type       = kTypeBF16;  ///< kTypeBF16 (30) or kTypeQ8_0 (8)
    const float* x_f32    = nullptr;    ///< device [M, K] FP32 activations
    float* y_f32          = nullptr;    ///< device [M, N] FP32 output
    int M                 = 0;
    int N                 = 0;
    int K                 = 0;          ///< multiple of 64
    AccumMode accum_mode  = AccumMode::Fp32Accum;
    void* scratch         = nullptr;    ///< >= dense_fp8_scratch_bytes(M, K)
    std::size_t scratch_bytes = 0;
};

/// Per-expert weight addressing for Ada FP8 E4M3 fused MoE prefill.
struct MoeWeightSource {
    const void* const* gate_ptrs = nullptr;
    const void* const* up_ptrs   = nullptr;
    const void* const* down_ptrs = nullptr;

    const void* const* blob_ptrs = nullptr;
    std::size_t blob_up_off   = 0;
    std::size_t blob_down_off = 0;

    const void* gate_base = nullptr;
    const void* up_base   = nullptr;
    const void* down_base = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride   = 0;
    std::size_t down_stride = 0;
};

/// Launch descriptor for native sm_89 FP8 E4M3 fused MoE prefill (IQ2_XXS, IQ2_S, Q2_K, Q3_K).
struct MoeFp8Params {
    const float* routed_in = nullptr;       ///< device [n_tok, dim] FP32
    MoeWeightSource weights{};
    int gate_type = 0;
    int up_type   = 0;
    int down_type = 0;
    int dim       = 1536;                   ///< multiple of 256
    int hidden    = 1536;                   ///< multiple of 256
    int n_expert  = 512;
    int n_slot    = 0;                      ///< 0 => n_expert
    const std::int32_t* slot_of = nullptr;
    int top_k     = 16;
    int n_tok     = 0;
    const std::int32_t* ids = nullptr;      ///< device [n_tok * top_k]
    const float* rw         = nullptr;      ///< device [n_tok * top_k]
    float swiglu_clamp      = 0.0f;
    float* latent_out       = nullptr;      ///< device [n_tok, dim] FP32
    bool accumulate         = false;
    bool dm16               = true;
    AccumMode accum_mode    = AccumMode::Fp32Accum;
    void* scratch           = nullptr;
    std::size_t scratch_bytes = 0;
};

/// Golden-36-style KLD / logit-parity verification summary for Stage-2 promotion gating.
struct KldGateReport {
    double mean_kld        = 0.0;  ///< Mean D_KL(P_ref || P_fp8) across rows
    double max_kld         = 0.0;  ///< Worst-row D_KL(P_ref || P_fp8)
    double cosine_sim      = 0.0;  ///< Global cosine similarity of logits
    double max_abs_diff    = 0.0;
    double top1_match_rate = 0.0;  ///< Fraction of rows with identical greedy argmax
    bool promote_default   = false;///< True iff mean_kld <= max_kld_limit && top1_match_rate >= min_top1
};

/// Zero-env dispatch & L2 persistence telemetry counters.
struct Stats {
    std::uint64_t dense_fp8_f32acc_calls = 0;
    std::uint64_t dense_fp8_f16acc_calls = 0;
    std::uint64_t moe_fp8_gu_calls       = 0;
    std::uint64_t moe_fp8_down_calls     = 0;
    std::uint64_t l2_pin_calls           = 0;
    std::uint64_t l2_reset_calls         = 0;
    std::uint64_t l2_pinned_bytes        = 0;
};

/// Device & capability queries.
AdaDeviceInfo query_device_info(int dev = -1) noexcept;
bool fp8_supported(int dev = -1) noexcept;
bool supported_moe_type(int quant_type) noexcept;

/// Pre-packed block-32 FP8 E4M3 dense weight view (`w_fp8[N, K]` + `w_scale[N, K/32]`).
/// Packed ONCE per layer (or at load time) to achieve peak Ada 128x128x64 cp.async FP8 TC throughput.
struct PackedFp8Weight {
    std::uint8_t* w_fp8  = nullptr;  ///< device [N, K] E4M3 bytes (16B aligned)
    float*        w_sc   = nullptr;  ///< device [N, K/32] FP32 block-32 scales
    int           N      = 0;
    int           K      = 0;
    AccumMode     mode   = AccumMode::Fp32Accum;
};

/// Dense FP8 E4M3 prefill GEMM API.
std::size_t dense_fp8_scratch_bytes(int M, int K) noexcept;
std::size_t packed_fp8_weight_bytes(int N, int K) noexcept;
bool pack_dense_weights_fp8(const void* src_weights, int src_type, int N, int K,
                            AccumMode mode, void* dst_buf, PackedFp8Weight& out_view, void* stream);
bool can_run_dense_fp8(const DenseFp8Params& p, int dev = -1) noexcept;
bool run_dense_fp8(const DenseFp8Params& p, void* stream);
bool run_dense_fp8_packed(const PackedFp8Weight& w, const float* x_f32, float* y_f32,
                          int M, void* scratch, std::size_t scratch_bytes, void* stream);

/// Fused MoE FP8 E4M3 prefill API.
std::size_t moe_fp8_scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok, bool dm16 = true) noexcept;
bool can_run_moe_fp8(const MoeFp8Params& p, int dev = -1) noexcept;
bool run_moe_fp8(const MoeFp8Params& p, void* stream);

/// Exact Golden-36 KLD & top-1 gate evaluating FP8 logits vs FP32/BF16 reference logits.
/// Computes softmax probabilities in FP64 with log-sum-exp stability for n_rows x vocab logits.
KldGateReport evaluate_kld_gate(const float* ref_logits, const float* fp8_logits,
                                int n_rows, int vocab,
                                double max_kld_limit = kDefaultMaxPromoteKld,
                                double min_top1_rate = kDefaultMinTop1Match) noexcept;

/// Ada sm_89 48 MiB L2 Cache Persistence (`cudaAccessPolicyWindow`) helpers.
bool pin_l2_persist_window(void* stream, const void* base_ptr, std::size_t num_bytes,
                           float hit_ratio = 1.0f, int dev = -1) noexcept;
bool reset_l2_persist_window(void* stream) noexcept;

/// Telemetry accessors.
Stats stats() noexcept;
void reset_stats() noexcept;

}  // namespace strata::hy4_flash::ada_fp8
