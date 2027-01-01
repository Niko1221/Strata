// include/strata/kernels/gdn_wide.hpp - the linear attention layer (GDN) of a one-conversation window in two or three launches (gdn_wide.cu, sm_80+).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Every result is bit for bit what the engine's own kernels give token by token.  Everything here is off until its switch is set, and declines
// (the caller then runs the engine's kernels) on a card or a shape it was not made for.
//
//   STRATA_DENSE_WIDE=1      Q8_0 products of 9..32 rows of x (2048 -> n, 4096 -> n, 512 -> n) by persistent INT8 tensor core blocks; the layer's two
//                            input products and its gates alpha / beta in one launch.  =2: the gate product z in a launch of its own (side stream)
//   STRATA_DENSE_WIDE_MIN_T  from how many rows on (default 9, 1..32)
//   STRATA_GDN_WIDE=1        9..32 tokens: convolution, state step, output norm and its q8_1 image in one launch.  =2: the output norm in a second one
//   STRATA_GDN_FUSE=1, 2     the same for 1..8 tokens; =3: as 1, and the gates by the new kernel when no product launch carries them
//   STRATA_DENSE_EARLY=n     the PDL trigger right after the wait instead of at the end: 1 products, 2 state, 4 norm, 8 gates (bits; default 0)
//   STRATA_DENSE_WIDE_FORM=1 the 2048- and 4096-wide products without tensor cores, on cards of 100 and more units (default 0: tensor cores)
//   STRATA_DENSE_WIDE_REGS=1 builds of the product and the state kernel with about 110 registers instead of 64, on cards of 100 and more units
//   STRATA_GDN_WIDE_CHECK=0  skips the comparison with the engine's kernels that gdn_wide_prepare makes once per card
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels {

/// One layer of a one-conversation window, rows [0, T).  Pointers as in verify.cpp; xq_out may be the buffer xq points to.
struct GdnWideLayer {
    const void* xq = nullptr;          // q8_1 of x, (T, n_embd / 32) blocks
    const float* x = nullptr;          // the layer's input, (T, n_embd)
    const void *w_qkv = nullptr, *w_z = nullptr;   // Q8_0
    float *qkv = nullptr, *z = nullptr;
    const uint16_t *wa = nullptr, *wb = nullptr;   // BF16, (h_v, n_embd)
    const float *dt = nullptr, *ssm_a = nullptr;
    float *gate = nullptr, *beta = nullptr;        // (T, h_v)
    float *state = nullptr, *hist = nullptr;
    const float* conv_w = nullptr;
    float* h = nullptr;                // (T, channels)
    const float* gamma = nullptr;
    float* y = nullptr;                // (T, value_dim)
    void* xq_out = nullptr;            // q8_1 of y, or nullptr
    int n_embd = 0, channels = 0, value_dim = 0, h_k = 0, h_v = 0, T = 0;
    float eps = 0.0f;
    bool commit = false;               // T == 1: the window keeps its token (history and state are written)
};

struct GdnWidePlan {
    int product = 0;      // 0 the engine's products, 1 qkv + z in one launch, 2 qkv and z in two launches
    int state = 0;        // 0 the engine's chain, 1 convolution + step + norm in one launch, 2 the norm in a second one
    bool gates = false;   // the gates by this file's kernel: in the product launch if there is one, else gdn_wide_gates
    bool any() const { return product != 0 || state != 0; }
};

/// Once per card, never inside a stream capture: shared memory limits, and the comparison with the engine's kernels.  Cheap when nothing is switched on.
void gdn_wide_prepare(void* stream);
/// What may run for this layer now (all zero: nothing).
GdnWidePlan gdn_wide_plan(const GdnWideLayer& l);
/// qkv (and z) and, with `gates`, alpha / beta, in one launch.  Only after a plan that says so.
void gdn_wide_products(const GdnWideLayer& l, bool with_z, bool gates, void* stream);
void gdn_wide_gates(const GdnWideLayer& l, void* stream);
/// mode = plan.state.  `late_z` (may be null): an event the z product was recorded in; the first kernel that reads z waits for it.
void gdn_wide_state(const GdnWideLayer& l, int mode, cudaEvent_t late_z, void* stream);

/// Q8_0 products (native_mmvq.cu).  false: nothing launched.
bool native_q8w_launch(const void* w, const void* x, float* y, int n_in, int n_out, int T, void* stream);
bool native_q8w_multi(const void* x, int n_in, int T, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2,
                      void* stream);

/// Tests: the switches of the environment replaced (-1 = the environment's).
void gdn_wide_force(int dense, int min_t, int state, int gates, int early);
void gdn_wide_force_form(int form);

}  // namespace strata::kernels
