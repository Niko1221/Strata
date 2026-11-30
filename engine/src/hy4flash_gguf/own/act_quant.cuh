// Device activation quantiser for RULE E (see act_format.hpp): one thread quantises one 32-value block.
// Clean-room: written from the rule, not from any other engine's kernels. Every float operation that the rule
// defines is spelled with an explicit round-to-nearest intrinsic, so the compiler can neither fuse a multiply into
// the following add (x * id + 0.5) nor change the order of the 32 additions of `s`: the result is bit-identical to the
// host reference quantize_act_block() whatever the optimisation flags (--use_fast_math included).
//
// Shared by the decode kernels (own_decode) and, later, the prompt GEMM.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "own/act_format.hpp"

namespace strata::hy4_flash::own {

/// round half away from zero, with the add kept a plain add.
__device__ __forceinline__ float round_half_away_dev(float v) {
    return v >= 0.0f ? floorf(__fadd_rn(v, 0.5f)) : -floorf(__fadd_rn(-v, 0.5f));
}

/// THE ONE PLACE the stored `s` field of a block is formed (rule E: the stored scale times the exact integer sum of the
/// rounded quants, one float32 multiply). v: the 32 values, q: their 32 quants, d: the stored scale. A change of the
/// rule is a change of this function and of act_format.hpp's quantize_act_block, nowhere else.
__device__ __forceinline__ float act_sum_field(const float (&v)[32], const int (&q)[32], float d) {
    (void) v;
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) sum_q += q[i];
    return __fmul_rn(d, static_cast<float>(sum_q));
}

/// Quantise the 32 values v[0..31] into *out (rule E). `v` must be a fully unrolled register array.
__device__ __forceinline__ void quantize_block_regs(const float (&v)[32], ActBlock* out) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const bool live = amax >= kActFlush;   // below kActFlush the block is flushed to zero (127 / amax would overflow)
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    int q[32];
    int packed[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        unsigned word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            float r = round_half_away_dev(__fmul_rn(v[4 * w + b], id));
            r = fminf(127.0f, fmaxf(-127.0f, r));
            q[4 * w + b] = static_cast<int>(r);
            word |= (static_cast<unsigned>(q[4 * w + b]) & 0xffu) << (8 * b);
        }
        packed[w] = static_cast<int>(word);
    }
    const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
    const float s = act_sum_field(v, q, d);
    // d, s, then the 32 int8: 40 bytes, 4-byte aligned (the engine's buffers are at least that).
    int* o = reinterpret_cast<int*>(out);
    o[0] = __float_as_int(d);
    o[1] = __float_as_int(s);
#pragma unroll
    for (int w = 0; w < 8; ++w) o[2 + w] = packed[w];
}

/// Load 32 consecutive floats (vector loads when `vec`: the pointer is 16-byte aligned).
template <bool VEC>
__device__ __forceinline__ void load32(const float* p, float (&v)[32]) {
    if (VEC) {
        const float4* q = reinterpret_cast<const float4*>(p);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 t = q[i];
            v[4 * i] = t.x;
            v[4 * i + 1] = t.y;
            v[4 * i + 2] = t.z;
            v[4 * i + 3] = t.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = p[i];
    }
}

}  // namespace strata::hy4_flash::own
