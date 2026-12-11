// include/strata/kernels/nvfp4_decode_sm120.hpp - Clean-room MIT Blackwell sm_120a hardware NVFP4 grouped decode/verify.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "strata/kernels/iq_kernels.hpp"

#include <cstdint>

namespace strata::kernels {

/// True when compiled with sm_120a/sm_121a hardware FP4 decode support and running on a Blackwell sm_120/sm_121 GPU
/// (STRATA_NVFP4_DEC_SM120=0 disables at runtime).
bool nvfp4_decode_sm120_available() noexcept;

/// Active resolved decode mode on the current device:
///   0 = off,
///   1 = INT8 W4A8 m16n8k16,
///   2 = native mxf4nvf4.m16n8k64 W4A4 Hot/Cold (cnt > 4),
///   3 = native mxf4nvf4.m16n8k64 W4A4 all active groups.
int nvfp4_decode_sm120_mode() noexcept;

/// Test/benchmark override: -1 = follow STRATA_NVFP4_DEC_SM120 env (default), 0 = disable,
/// 1 = INT8 W4A8 m16n8k16, 2 = native mxf4nvf4 W4A4 Hot/Cold, 3 = native mxf4nvf4 W4A4 all groups.
void nvfp4_decode_sm120_set_override(int mode) noexcept;

/// Hardware Blackwell sm_120a grouped NVFP4 (type 40) MoE decode/verify (fused gate+up+SwiGLU+quant -> down).
/// Mode 1 uses INT8 m16n8k16 + Q8_1 hq_scratch; modes 2/3 dispatch native mxf4nvf4.m16n8k64 in All-TC mode
/// using hq_scratch trailing slack for tile descriptors. Returns false if unsupported shape/device.
bool nvfp4_decode_sm120_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                const void* x_q8_1, void* hq_scratch, float* out, void* stream);

/// Full-scratch Blackwell grouped NVFP4 Tensor Core dispatch supporting Hot/Cold split (mode 2) and All-TC (mode 3)
/// via mxf4nvf4.m16n8k64 as well as INT8 W4A8 (mode 1). `scratch` spans [0 .. 3*fa + hqb).
/// When `ran_hot_only` is non-null, *ran_hot_only is set true if only hot groups (cnt > 4) were computed and the
/// caller must dispatch cold groups (cnt <= 4) separately.
bool nvfp4_decode_sm120_grouped_tc(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                   const void* x_q8_1, void* scratch, float* out, void* stream,
                                   bool allow_hot_cold, bool* ran_hot_only);

}  // namespace strata::kernels
