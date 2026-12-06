// include/strata/kernels/dflash2_nvfp4_sm120.hpp - Clean-room MIT Blackwell (sm_120a/sm_121a) mxf8f6f4 + mxf4nvf4 DFlash2 kernels.
//
// MIT License
// Copyright (c) 2026 Strata contributors
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Nvfp4KStep = 64;
constexpr int kDf2Nvfp4M = 16;
constexpr int kDf2Nvfp4TileBytes = 576;     // 512 B MMA-swizzled nibbles + 64 B scales (exact Q4_0 footprint)
constexpr int kDf2Nvfp4ActBlkBytes = 320;   // NVFP4 activation block for draft head (256 B uint2 b[32] + 32 B sc + 32 B gb)
constexpr int kDf2Mxfp8ActBlkBytes = 528;   // MXFP8 E4M3 activation block for lossless Q4_0 body (512 B uint2 b[2][32] + 16 B ue8m0 sc[2][8])
constexpr int kDf2Nvfp4HeadBlocks = 160;    // 160 CTAs x 16 = 2560 candidates/row (94% of RTX 5090 170 SMs)

struct Df2Nvfp4Mat {
    const void* w;      // MMA-swizzled lossless Q4_0 weight tiles [n_out/16][n_in/64] (576 B/tile)
    const float* wg;    // unused for lossless Q4_0 body (nullptr); kept for NVFP4 head repack test parity
    float* out;         // row-major output [ncols][n_out]
    int n_out;          // multiple of 16
};

/// True when compiled with sm_120a/sm_121a and running on a Blackwell CC 12.x device.
bool df2_nvfp4_sm120_available() noexcept;

/// True when the target head quant type can be repacked to NVFP4 at bind time (Q6_K, Q8_0, BF16, F16, Q4_0).
bool df2_nvfp4_head_type_supported(int quant_type) noexcept;

/// Bytes required for MXFP8 body activation tiles covering `ncols` columns and width `n_in` (multiple of 64).
inline size_t df2_nvfp4_act_bytes(int n_in, int ncols) noexcept {
    const size_t tiles = (size_t) ((ncols + 7) / 8);
    const size_t ns = (size_t) (n_in / kDf2Nvfp4KStep);
    return tiles * ns * (size_t) kDf2Mxfp8ActBlkBytes;
}

/// Bytes required for NVFP4 draft-head activation tiles covering `ncols` columns and width `n_in` (multiple of 64).
inline size_t df2_nvfp4_head_act_bytes(int n_in, int ncols) noexcept {
    const size_t tiles = (size_t) ((ncols + 7) / 8);
    const size_t ns = (size_t) (n_in / kDf2Nvfp4KStep);
    return tiles * ns * (size_t) kDf2Nvfp4ActBlkBytes;
}

/// Bytes required for MMA-swizzled NVFP4 weights of `n_out` rows (padded to 16) x `n_in` (multiple of 64).
inline size_t df2_nvfp4_weight_bytes(int64_t n_out, int64_t n_in) noexcept {
    const int64_t m16 = (n_out + kDf2Nvfp4M - 1) / kDf2Nvfp4M;
    const int64_t ns = n_in / kDf2Nvfp4KStep;
    return (size_t) (m16 * ns * kDf2Nvfp4TileBytes);
}

/// Load-time lossless repack: GGML Q4_0 blocks [n_out][n_in] -> MMA-swizzled Q4 tiles (exact same byte count, 0 bits lost).
void df2_nvfp4_repack_q4(const void* q4_blocks, void* swizzled_tiles, float* w_g_unused, int n_out, int n_in, void* stream);

/// Bind-time repack of the target head rows [n_out][n_in] (Q6_K/Q8_0/BF16/F16/Q4_0) -> padded MMA-swizzled NVFP4 tiles + w_g[n_out_pad].
void df2_nvfp4_repack_head(const void* src_rows, int quant_type, void* nvfp4_tiles, float* w_g, int n_out, int n_in, void* stream);

/// Quantize row-major FP32 activations [ncols][n_in] -> pre-swizzled MXFP8 E4M3 body tiles.
void df2_nvfp4_quant_rows(const float* x, int n_in, int ncols, void* act_out, void* stream);

/// Quantize row-major FP32 activations [ncols][n_in] -> pre-swizzled NVFP4 tiles for draft head.
void df2_nvfp4_quant_rows_head(const float* x, int n_in, int ncols, void* head_act_out, void* stream);

/// Quantize planar int8 activations (xq [ncols][n_in], xd [ncols][n_in/32]) -> pre-swizzled MXFP8 body tiles (bit-exact with ring log).
void df2_nvfp4_quant_planar_int8(const int8_t* xq, const float* xd, int n_in, int ncols, void* act_out, void* stream);

/// RMSNorm(x) * gamma -> optional xn + pre-swizzled MXFP8 body tiles.
/// When xq_log && xd_log are non-null, also writes planar int8 log codes and quantizes MXFP8 from dequant(xq_log, xd_log) for exact rebuild parity.
void df2_nvfp4_rms_quant(const float* x, const float* gamma, float* xn, int ncols, int H, float eps, void* act_out,
                         int8_t* xq_log, float* xd_log, void* stream);

/// Dynamic 2-tap grouped conv(x) -> pre-swizzled MXFP8 body tiles (rows <= 8).
void df2_nvfp4_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H,
                          int group, void* act_out, void* stream);

/// h += conv(x), then RMSNorm(h) * gamma -> optional xn + pre-swizzled MXFP8 body tiles (rows <= 8).
/// When shift_drop_row0 is true (final layer), rows 1..rows-1 are written to columns 0..rows-2 of act_out (MXFP8 for hsel)
/// and optionally head_act_out (NVFP4 for head_topk).
void df2_nvfp4_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h,
                              const float* gamma, float* xn, int rows, int H, int group, float eps, void* act_out,
                              bool shift_drop_row0, void* stream, void* head_act_out = nullptr);

/// Attention partial merge (matching df2_attention_bf16 dynamic chunking) directly into pre-swizzled MXFP8 body tiles for o_proj.
void df2_nvfp4_attn_merge(const float* part, const int32_t* anchor_pos, int window, int q_heads, void* act_out, void* stream);

/// Zero-SMEM Blackwell mxf8f6f4.m16n8k32 lossless Q4_0 x E4M3 GEMM for 1..3 matrices (`ncols >= 1`).
void df2_nvfp4_gemm(const Df2Nvfp4Mat* mats, int n_mats, const void* act, int n_in, int ncols, void* stream);

/// Fused lossless Q4_0 gate_proj + up_proj + SiLU(gate)*up -> pre-swizzled MXFP8 body tiles (`I % 64 == 0`, `ncols <= 8`).
void df2_nvfp4_gate_up_swiglu(const void* w_gate, const float* wg_gate, const void* w_up, const float* wg_up,
                              const void* act_in, int I, int n_in, int ncols, void* act_out, void* stream);

/// Fused L2-resident NVFP4 draft head GEMM (mxf4nvf4.m16n8k64) + per-CTA top-16 + final top-16 merge (`ncols <= 8`, `n_in % 64 == 0`).
/// `act_in` must be NVFP4 head activation tiles (`df2_nvfp4_head_act_bytes`).
void df2_nvfp4_head_topk(const void* w_head, const float* wg_head, const void* act_in, int n_vocab, int n_in,
                         const int32_t* idx_map, int ncols, uint32_t* scratch, float* val_out, int32_t* tok_out,
                         void* stream);

/// Pure NVFP4 mxf4nvf4 GEMM helper (used by parity test to verify Q6_K -> NVFP4 head repack cosine directly).
void df2_nvfp4_gemm_fp4(const Df2Nvfp4Mat* mats, int n_mats, const void* head_act, int n_in, int ncols, void* stream);

}  // namespace strata::kernels
