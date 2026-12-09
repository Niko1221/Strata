// src/q4lite/q4_moe_cpu.hpp - CPU reference of the Qwen4 routed experts: decode + dot for every superblock code (1..8 of q4_codec.hpp) and a full expert
// (gate/up, SwiGLU, / S_xd, FWHT-128, down), BIT-IDENTICAL to the GPU kernels of q4_moe.cu on the float-activation path and, with `q8`, on the Q8_1 path.
//
// The GPU computes one output row with a warp: lane l owns the 8 consecutive weights 8l .. 8l+7 of every 256-weight superblock and accumulates
//     s = 0; for j in 0..7: s = fma(q_j, x_j, s);   acc = fma(eff, s, acc)          (eff = D * (u[l / 8] / 255.0f))
// over the superblocks; the 32 lane sums are added by the xor butterfly  for o in 16, 8, 4, 2, 1: v[l] += v[l ^ o].  Here the 32 lanes are a loop.
// Q8_1 path: the activation is quantised in 64-wide blocks (d = amax / 127, q = rint(x / d), s = d * sum q) and a lane does
//     isum = sum_j qw_j * qx_j (int32, exact);  signed codes (1, 7, 8): acc = fma(eff * d_x, float(isum), acc);
//     S2..S6_K (q = byte - half):  acc = fma(eff, fma(d_x, float(isum), -((half * 0.125f) * s_x)), acc).
// The activations are the already FWHT-128-rotated input (fwht128 below) of the expert.
#pragma once

#include <cstdint>
#include <vector>

#include "q4_codec.hpp"

namespace strata::q4lite::cpu {

float half_to_float(uint16_t h);

// The built-in E8P codebook (q4_codec.hpp build_e8p_codebook), 256 x 8 bytes; the engine may pass the file's sq.e8p_tables instead (they are checked equal by the tests)
const uint8_t* e8p_table();

struct Q8Block {   // the 64-wide Q8_1 block, the layout of the GPU's Q8Blk (72 B)
    int8_t qs[64];
    float d;
    float s;
};
static_assert(sizeof(Q8Block) == 72, "Q8Block is 72 B");

// raw integers of one superblock: q_raw[i] = the byte value for the unsigned codes 2..6, the signed integer for 1, 7, 8.  eff[g] = D * (u[g] / 255.0f).
void sb_decode_raw(int code, const uint8_t* blk, int32_t q_raw[256], float eff[4], const uint8_t* e8p = nullptr);
// the decoded weights q * eff (float32) of K weights (K % 256 == 0)
void decode_row(int code, const uint8_t* row, int K, float* w, const uint8_t* e8p = nullptr);

// out = dot(W_row, x) with the GPU's accumulation order (float activations), K % 256 == 0
float dot_row(int code, const uint8_t* row, int K, const float* x, const uint8_t* e8p = nullptr);
float dot_row_q8(int code, const uint8_t* row, int K, const Q8Block* xq, const uint8_t* e8p = nullptr);

void quant_q8(const float* x, Q8Block* out, int K);   // K % 64 == 0
void fwht128(const float* x, float* y, int K);        // per 128-block, K % 128 == 0 (x and y may be the same array)

// One routed expert slab.  body = start of the slab (fp16 S_xd[I], W_gu at 2I, W_dn at dn_off).
struct ExpertSlab {
    const uint8_t* body = nullptr;
    int gu_code = 0, dn_code = 0;
    uint32_t dn_off = 0;
};
// x_rot[D] = FWHT-128(x).  ye[D] = the expert's output (not scaled by its routing weight).  lim <= 0: plain silu(g) * u.
void expert_forward(const ExpertSlab& e, int D, int I, const float* x_rot, float lim, bool post_silu, bool q8, float* ye, const uint8_t* e8p = nullptr);
// the two halves separately (as the GPU launches them): gu[2I] = W_gu . x_rot; act[I] = FWHT(swiglu(gu) / S_xd) (float form; quantise it with quant_q8 for the Q8 form); ye[D] = W_dn . act
void expert_gu(const ExpertSlab& e, int D, int I, const float* x_rot, bool q8, float* gu, const uint8_t* e8p = nullptr);
void expert_act(const ExpertSlab& e, int I, const float* gu, float lim, bool post_silu, float* act);
void expert_dn(const ExpertSlab& e, int D, int I, const float* act, bool q8, float* ye, const uint8_t* e8p = nullptr);

}  // namespace strata::q4lite::cpu
