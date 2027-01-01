// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/kernels/chats_kernels.hpp - kernels for the steps of several chats (core/chats.hpp).  CUDA only.
#pragma once

#include "strata/kernels/verify_kernels.hpp"

#include <cstdint>

namespace strata::kernels {

/// The state step of several chats in one launch: group i runs rows [first[i], first[i] + ntok[i]) over its own chat's state, which is only read, and
/// leaves the unnormalized outputs in `y` (gdn_out_norm_rows makes the rest).  Every head of every chat is cut into 16 blocks of 8 state columns, one
/// warp each, as gdn_step_split8_kernel cuts the head of a single chat; the arithmetic of gdn_step_norm_groups, bit for bit.
void gdn_step_groups_split8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta, float* y, int h_k, int h_v,
                            void* stream);
/// The current device runs it (sm_75 on).
bool gdn_step_groups_split8_ok();
/// verify_kernels.cu: the output norm of rows [0, n_tok), whichever chat they belong to, and their q8_1 image (xq_out, may be null).  An event given to
/// gdn_norm_waits_for before is waited for here.
void gdn_out_norm_rows(const float* z, const float* gamma, float eps, float* y, int h_v, int n_tok, void* xq_out, void* stream);

/// INT8 K/V: cells [cell0, cell0 + n) of one state into the same cells of another, each through its own page table.
struct KvQ8Pools {
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
};
void kv_copy_cells_q8(const KvQ8Pools& from, const KvQ8Pools& to, int64_t cell0, int64_t n, int kv_heads, int head_dim, int page_size, void* stream);

}  // namespace strata::kernels
