// include/strata/kernels/expert_wide.hpp - a layer's experts for checking steps of 9 to 32 tokens in one kernel (src/kernels/cuda/expert_wide.cu).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_EXPERT_WIDE=1: gate, up and down of the routed experts, the shared expert and the shared expert's gate value in one launch.
//                   =2: the same blocks in two launches, gate and up first, then down.
// Unset or 0: off, the engine does what it did before.
#pragma once

#include <cstdint>

namespace strata::kernels {

struct NativeExpertLayout;

struct ExpertWideShared {
    const void *gate = nullptr, *up = nullptr, *down = nullptr;   // Q8_0 rows, 512 x 2048, 512 x 2048, 2048 x 512
    void* hq = nullptr;                                           // room for its hidden vectors: n_tok x 16 blocks of 36 bytes
    float* out = nullptr;                                         // n_tok x 2048, before the gate is applied
    const uint16_t* gate_row = nullptr;                           // 2048 weights (BF16) of the gate, or nullptr: somebody else computes it
    const float* x = nullptr;                                     // n_tok x 2048, the gate's input
    float* gate_value = nullptr;                                  // n_tok values, before the sigmoid
};

/// STRATA_EXPERT_WIDE: 0 off, 1 one launch, 2 two launches.  expert_wide_force: tests; -1 = the environment's choice.
int expert_wide_mode();
void expert_wide_force(int mode);

/// Whether a step of n_tok tokens takes the kernel on this card with these formats (gate/up: IQ4_XS, Q4_K, Q3_K, Q2_K; down: IQ4_XS, Q4_K).
bool expert_wide_takes(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int n_tok);

/// A control record on the card for launches with this scratch (one per verifier, 16 a card).  false: none left.  expert_wide_launch reserves it, too.
bool expert_wide_reserve(const void* scratch);

/// The arguments of native_expert_grouped, and the shared expert.  parts gets the same bytes as from native_expert_grouped.
/// false: nothing was launched.
bool expert_wide_launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const int32_t* ent_tok, int n_tok, const void* x_q8_1, void* scratch, float* parts,
                        const ExpertWideShared& shared, void* stream);

}  // namespace strata::kernels
