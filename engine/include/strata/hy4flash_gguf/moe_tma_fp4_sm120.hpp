// Cleanroom C9: Blackwell sm_120a Warp-Specialized TMA/cp.async.bulk + mbarrier Fused MoE Prefill
// + Native kind::mxf4nvf4 (MXFP4 type 39 / NVFP4 type 40) Tensor-Core GEMM/MoE + L2 Cache Persistence.
//
// Strictly guarded under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200` so this module
// compiles cleanly with 0 B stack/spills on sm_80, sm_86, sm_89, AND sm_120a!
//
// Key features:
//   1. Warp-Specialized Producer-Consumer Fused MoE Prefill (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`):
//      - 4 producer/decoder warps + 8 MMA consumer warps joined by 3-stage SMEM ring + `mbarrier`
//        (`cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` + `mbarrier.try_wait.parity`,
//        ZERO `__syncthreads()` inside the K-loop!).
//      - `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with exact `0x4B400000` bias trick +
//        fused Gate+Up+Clamped SwiGLU+in-register Q8_1 quantization and Down projection.
//      - Dynamic per-expert pointer tables `exp_ptrs[e]` (zero CUtensorMap rebuild per step!).
//   2. Native Blackwell `sm_120a` `kind::mxf4nvf4` (`m16n8k64` = 2x INT8/FP8 TC TOPS!):
//      - Direct GGUF `MXFP4` (`type 39`, 17 B / 32 vals, `UE8M0`) via `scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`.
//      - Direct GGUF `NVFP4` (`type 40`, 36 B / 64 vals, `UE4M3`) via `scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`.
//      - Cleanroom FP32 -> MXFP4 / NVFP4 activation quantizers matching exact E2M1 + UE8M0/UE4M3 specs.
//   3. Blackwell L2 Cache Persistence (`L2PersistenceWindow`):
//      - Pins hot dense/router/shared-expert weights in 48–128 MiB Blackwell L2 via
//        `cudaStreamSetAttribute(..., cudaStreamAttributeAccessPolicyWindow)` (`cudaAccessPropertyPersisting`).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::sm120_moe {

/// Supported quant types for C9 kernels (matching GGUF IDs in `own_decode.hpp`).
constexpr int kTypeQ2_K    = 10;
constexpr int kTypeQ3_K    = 11;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeMXFP4   = 39;   ///< 32 elems = 1 B UE8M0 + 16 B split E2M1 nibbles (17 B)
constexpr int kTypeNVFP4   = 40;   ///< 64 elems = 4 B UE4M3 (per-16) + 32 B split E2M1 nibbles (36 B)

/// Activation block bytes for C9 warp-specialized INT8 pipeline: 64 int8 + 2 float scales + 2 float sums = 80 B.
constexpr int kWsActBlockBytes = 80;

/// Packed FP4 activation block bytes (64 elems):
///   - MXFP4: 32 B packed E2M1 (contiguous pairs) + 2 B UE8M0 (per-32) + 14 B pad = 48 B (16 B aligned)
///   - NVFP4: 32 B packed E2M1 (contiguous pairs) + 4 B UE4M3 (per-16) + 12 B pad = 48 B (16 B aligned)
constexpr int kFp4ActBlockBytes = 48;

/// Launch descriptor for Blackwell `sm_120a` warp-specialized TMA/bulk + mbarrier fused MoE prefill.
struct WsMoePrefillParams {
    const void* act_q8 = nullptr;           ///< [n_rows, K/64 * 80 B] quantized activations (from `quantize_act_ws_q8`)
    const void* const* gate_ptrs = nullptr; ///< [n_experts] device pointers (or nullptr to use flat base+stride)
    const void* const* up_ptrs   = nullptr;
    const void* const* down_ptrs = nullptr;
    const void* gate_base = nullptr;
    const void* up_base   = nullptr;
    const void* down_base = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride   = 0;
    std::size_t down_stride = 0;
    int gate_type = kTypeIQ2_XXS;
    int up_type   = kTypeIQ2_XXS;
    int down_type = kTypeIQ2_XXS;
    int n_experts = 1;
    const std::int32_t* expert_off = nullptr; ///< [n_experts + 1] grouped row offset per expert
    const std::int32_t* row_src = nullptr;    ///< [total_rows] source token index for Gate+Up gather (nullptr => identity)
    int total_rows = 0;
    int dim = 1536;                         ///< Multiple of 256
    int hidden = 1536;                      ///< Multiple of 256
    float swiglu_clamp = 10.0f;             ///< <= 0 disables clamp
    void* inter_q8 = nullptr;               ///< [total_rows, hidden/64 * 80 B] fused Gate+Up+SwiGLU quantized intermediate
    float* down_out = nullptr;              ///< [total_rows, dim] FP32 down-projection output
};

/// Launch descriptor for native `sm_120a` `kind::mxf4nvf4` (`m16n8k64`) GEMM / batched MoE.
struct Fp4TcGemmParams {
    int weight_type = kTypeNVFP4;           ///< kTypeMXFP4 (39) or kTypeNVFP4 (40)
    const void* act_fp4 = nullptr;          ///< [M, K/64 * 48 B] from `quantize_act_fp4`
    const void* weights = nullptr;          ///< [N, K/32*17] (MXFP4) or [N, K/64*36] (NVFP4) raw GGUF blocks!
    float* out = nullptr;                   ///< [M, N] FP32 output
    int M = 0;
    int N = 0;                              ///< Multiple of 64
    int K = 0;                              ///< Multiple of 64 (256 recommended)
};

/// Blackwell L2 persistence configuration & status.
struct L2PersistInfo {
    bool supported = false;
    std::size_t l2_total_bytes = 0;
    std::size_t max_persisting_bytes = 0;
    std::size_t configured_bytes = 0;
};

/// Zero-env feature telemetry & dispatch proof counters for C9.
struct Sm120MoeStats {
    std::uint64_t tma_ws_gu_calls = 0;
    std::uint64_t tma_ws_down_calls = 0;
    std::uint64_t mxfp4_tc_calls = 0;
    std::uint64_t nvfp4_tc_calls = 0;
    std::uint64_t l2_pin_calls = 0;
    std::uint64_t l2_pinned_bytes = 0;
};

/// Runtime capability check: returns true iff device is Blackwell (`sm_120+`, compute major >= 12)
/// AND binary contains compiled `sm_120a` device code.
bool sm120_available(int device = -1) noexcept;
bool ws_type_supported(int quant_type) noexcept;

/// Quantize FP32 `[rows, K]` -> 80-byte-per-64-val blocks (64 int8 + 2 float scales + 2 float sums) for WS MoE.
bool quantize_act_ws_q8(const float* x, int rows, int K, void* out_q8, void* stream);

/// Blackwell `sm_120a` warp-specialized `cp.async.bulk` + `mbarrier` fused Gate+Up+SwiGLU+Quant (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`).
bool run_ws_moe_gu_swiglu(const WsMoePrefillParams& p, void* stream);

/// Blackwell `sm_120a` warp-specialized `cp.async.bulk` + `mbarrier` Down projection (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`).
bool run_ws_moe_down(const WsMoePrefillParams& p, void* stream);

/// Quantize FP32 `[M, K]` -> 48-byte-per-64-val native MXFP4 (UE8M0) or NVFP4 (UE4M3) activation blocks.
bool quantize_act_fp4(const float* x, int M, int K, int fp4_type, void* out_fp4, void* stream);

/// Native Blackwell `sm_120a` `mma.sync.aligned.m16n8k64.kind::mxf4nvf4` GEMM reading raw GGUF `MXFP4` (39) / `NVFP4` (40)!
bool run_fp4_tc_gemm(const Fp4TcGemmParams& p, void* stream);

/// Query Blackwell L2 persisting cache limits and pin/unpin a hot weight window on `stream`.
L2PersistInfo query_l2_persist(int device = -1) noexcept;
bool set_l2_persist_window(void* stream, const void* base_ptr, std::size_t num_bytes,
                           float hit_ratio = 1.0f, int device = -1) noexcept;
bool reset_l2_persist_window(void* stream) noexcept;

/// Telemetry accessors.
Sm120MoeStats stats() noexcept;
void reset_stats() noexcept;

}  // namespace strata::hy4_flash::sm120_moe
