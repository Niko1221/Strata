// strata/kernels/mla_prefill_unabsorbed.hpp - prompt attention in the unabsorbed MLA form.
//
//   out[t][h][:] = sum_j softmax_j(scale * (q_nope[t][h] . k_nope[j][h] + q_rope[t][h] . k_pe[j])) * v[j][h][:]
//
// This is the standard MHA form of MLA: k_nope and v have been materialised per head from the latent cache
// (k_nope[j][h] = W_kb[h] c_lat[j], v[j][h] = W_vb[h] c_lat[j]).  Its per-pair arithmetic is 128 + 64 + 128
// MAC per head against the absorbed form's 576 + 512, which is why a prompt takes this path while decode keeps
// the absorbed kernel.
//
// Dense causal visibility with slot == position: slot j is visible to query t when j <= position(t).
// Geometry is fixed to Xing4's (qk_head = 192 = 128 nope + 64 rope, v_head = 128); a caller with another shape
// gets cudaErrorInvalidValue and keeps the absorbed path.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace strata::kernels {

struct MlaPrefillArgs {
    int n_head = 0;     // heads per token
    int n_tok = 0;      // query tokens of this chunk
    int n_kv = 0;       // cache slots (positions) the chunk sees, including itself
    int nope = 128;     // unrotated query/key channels
    int n_rot = 64;     // rotary channels
    int v_head = 128;   // value channels per head

    const float* q = nullptr;        // [tok][head][qk_head] f32; the rope tail is RAW here
    const float* q_pe = nullptr;     // [tok][head][n_rot] f32; the same rope tail after RoPE
    const uint16_t* k = nullptr;     // [kv][head][nope] f16 (already expanded from the latent)
    const uint16_t* v = nullptr;     // [kv][head][v_head] f16
    const uint16_t* pe = nullptr;    // [kv][n_rot] f16 (shared by every head)
    float* out = nullptr;            // [tok][head][v_head] f32
    float scale = 0.0f;
    int pos_base = 0;                // absolute position of query 0; slot == position
};

// Returns cudaSuccess, or cudaErrorInvalidValue for a shape this kernel does not serve.
cudaError_t mla_prefill_unabsorbed(const MlaPrefillArgs& a, cudaStream_t st);

}  // namespace strata::kernels
