// include/strata/kernels/nvfp4_decode_sm120.hpp - Clean-room MIT Blackwell sm_120a hardware NVFP4 grouped decode/verify.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "strata/kernels/iq_kernels.hpp"

#include <cstdint>

namespace strata::kernels {

/// Hot/Cold split threshold (mode 2): a group with cnt >= kTcHotMinCnt runs on the native
/// mxf4nvf4 tiles; groups with cnt <= kTcHotMaxCnt stay on the lossless W4A8 kernels.
/// Measured on RTX 5090 (2026-12): mxf4nvf4 tiles only pay off from cnt ~13 upward
/// (cnt 12 is parity, cnt 5..8 run 0.63x..0.75x of W4A8), so the cold side ends at
/// kTcHotMinCnt - 1 = 12. Both numbers must stay consistent with the cold W4A8 fallback
/// launches in iq_kernels.cu (they skip groups with cnt > kTcHotMinCnt - 1).
inline constexpr int kTcHotMinCnt = 13;
inline constexpr int kTcHotMaxCnt = kTcHotMinCnt - 1;

/// Tile-budget divisor for the Hot/Cold path: max_tiles = cap_entries / kTcMaxTilesDiv must be a
/// provable upper bound on the real tile count. A hot group of cnt entries needs ceil(cnt/kTcBN)
/// tiles (kTcBN = 16 in nvfp4_decode_sm120.cu), and for every cnt >= kTcHotMinCnt,
/// ceil(cnt/16) <= floor(cnt/8); summing over groups, where cold entries only enlarge the budget,
/// gives sum(ceil(cnt_i/16)) <= floor(cap_entries/8). The tile builder drops tiles past the bound
/// silently, so changing kTcHotMinCnt or kTcBN requires re-proving this invariant
/// (tools/test_nvfp4_sm120_contract.py checks it exhaustively).
inline constexpr int kTcMaxTilesDiv = 8;

/// True when compiled with sm_120a/sm_121a hardware FP4 decode support and running on a Blackwell sm_120/sm_121 GPU
/// (STRATA_NVFP4_DEC_SM120=0 disables at runtime).
bool nvfp4_decode_sm120_available() noexcept;

/// Active resolved decode mode on the current device:
///   0 = off,
///   1 = INT8 W4A8 m16n8k16,
///   2 = native mxf4nvf4.m16n8k64 W4A4 Hot/Cold (cnt >= kTcHotMinCnt),
///   3 = native mxf4nvf4.m16n8k64 W4A4 all active groups (cap_entries > 10).
int nvfp4_decode_sm120_mode() noexcept;

/// Test/benchmark override: -1 = follow STRATA_NVFP4_DEC_SM120 env (default), 0 = disable,
/// 1 = INT8 W4A8 m16n8k16, 2 = native mxf4nvf4 W4A4 Hot/Cold, 3 = native mxf4nvf4 W4A4 all groups.
void nvfp4_decode_sm120_set_override(int mode) noexcept;

/// Hardware Blackwell sm_120a grouped NVFP4 (type 40) MoE decode/verify (fused gate+up+SwiGLU+quant -> down).
/// Mode 1 uses INT8 m16n8k16 + Q8_1 hq_scratch; mode 3 dispatches native mxf4nvf4.m16n8k64 in All-TC mode
/// using hq_scratch trailing slack for tile descriptors. Mode 2 (Hot/Cold) needs `allow_hot_cold` and a full
/// `scratch`; this entry has neither, so mode 2 returns false instead of silently escalating to full W4A4.
/// Returns false if unsupported shape/device.
bool nvfp4_decode_sm120_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                const void* x_q8_1, void* hq_scratch, float* out, void* stream);

/// Full-scratch Blackwell grouped NVFP4 Tensor Core dispatch supporting Hot/Cold split (mode 2) and All-TC (mode 3)
/// via mxf4nvf4.m16n8k64 as well as INT8 W4A8 (mode 1). `scratch` spans [0 .. 3*fa + hqb).
/// Mode 2 requires `allow_hot_cold` and non-null `scratch`; otherwise it returns false (the caller then runs the
/// lossless W4A8 path) instead of silently escalating to full W4A4.
/// When `ran_hot_only` is non-null, *ran_hot_only is set true if only hot groups (cnt >= kTcHotMinCnt) were
/// computed and the caller must dispatch cold groups (cnt <= kTcHotMaxCnt) separately.
bool nvfp4_decode_sm120_grouped_tc(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                   const void* x_q8_1, void* scratch, float* out, void* stream,
                                   bool allow_hot_cold, bool* ran_hot_only);

}  // namespace strata::kernels
