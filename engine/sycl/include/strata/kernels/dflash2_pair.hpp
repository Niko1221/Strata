#pragma once

#include "strata/kernels/dflash2.hpp"

namespace strata::kernels {

constexpr int kDf2BatchSlots = 4;
constexpr int kDf2BatchDrafts = 12;

struct Df2BatchInput {
    const void* codes[kDf2BatchSlots]{};
    const float* scales[kDf2BatchSlots]{};
};

struct Df2BatchOutput {
    float* slots[kDf2BatchSlots]{};
};

/// Additional Qwen4 panels, made from the native SYCL Q4_0 tiles. The
/// projection returns false before submitting if a normal GEMM is needed.
void df2_q4_panel(const void* tiled, void* panel, int k, int rows, void* stream);
bool df2_q4_panel_gemm(const Df2Mat* mats, const void* const* panels, int n, const void* xq, const float* xd,
                       int k, int columns, void* stream);

/// Single-slot Qwen4 MLP, eight rows, width 2048, group 16 and intermediate
/// width 6144. Each weight pointer names a complete aligned Q4_0 panel.
void df2_mlp_conv_quant(const float* x, const float* dyn, const float* base, const uint8_t* gate_panel,
                        const uint8_t* up_panel, void* xq, float* xd, void* stream);
void df2_mlp_swiglu_quant(const float* gate, const float* up, const uint8_t* down_panel,
                          void* xq, float* xd, void* stream);

/// Share tiled Q4_0 weight loads across slots with the same number of rows.
void df2_gemm_batch(const Df2Mat* mats, const Df2BatchOutput* outputs, int n,
                    Df2BatchInput activations, int slots, int columns, int n_in, void* stream);

/// The four-row causal block is available with the default SIMD16 attention.
bool df2_short_block_supported();
void df2_short_block_attention(const float* q, const float* kring, const float* vring,
                               const float* kblk, const float* vblk, const int32_t* anchor_pos,
                               int ring_slots, int window, int q_heads, int kv_heads, float* part,
                               void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch_ptr);

/// Eight-row causal Qwen4 draft with a 256-token window and a weighted first tile.
void df2_qwen4_history(const float* q, const float* kring, const float* vring, const float* kblk,
                       const float* vblk, const int32_t* anchor_pos, int ring_slots, float* part,
                       void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch_ptr);

/// A single Q8_0 head projection for 9–12 columns. Other head layouts use the
/// native projection in groups of at most eight columns.
void df2_batch_head_mmvq(int type, const void* weights, const void* x, float* y,
                        int n_in, int n_out, int cols, void* stream);

}  // namespace strata::kernels
