// The activation block of the Hy4-Flash GGUF engine's own quantised products. One definition for the GPU decode
// kernels, the GPU prompt GEMM, the CPU expert rows and their tests.  Clean-room: designed for accuracy against the
// exact float64 product, not to reproduce any other engine's bits.
//
// RULE E (this engine's rule; it replaced a first draft, "rule D", after the measurement below).  An activation row of
// K floats (K a multiple of 32) is cut into K/32 blocks.  For a block:
//     amax = max_i |x_i|                                 (float32)
//     id   = 127 / amax            (a block with amax < 1e-30 is FLUSHED: d = 0, s = 0, every q = 0; 127/amax would overflow float32)
//     q_i  = round_half_away_from_zero(x_i * id)          (int8, |q_i| <= 127)
//     d    = amax / 127            (0 when the block is flushed)                (float32, STORED AS float32)
//     s    = d * (float) sum_i q_i                       (float32, STORED AS float32; the sum of the ROUNDED integers)
// and the block is { float d; float s; int8 q[32]; } = 40 bytes.
//
// Why these choices (measured by the PG worker, tests/hy4flash_gguf/act_rule_accuracy_test.cpp: error |dot - exact f64| /
// sum|w x| on real Q4_K weight blocks, K = 256 and 1536, five activation families):
//  * d is kept in float32. A half-precision scale adds a relative 2^-11 error to every product of the block (the
//    integers were computed with the unrounded scale), a systematic bias that float32 storage removes for 4 more bytes.
//  * s is the scale times the sum of the ROUNDED integers, in float32 (not half). A Q4_K weight is the difference of two
//    large, nearly equal parts (d*sc*q and dmin*m); the product is accurate only when the activation's rounding error
//    meets BOTH parts consistently, which is what s = d*sum(q) does (the error cancels). The sum of the original floats
//    (the first draft) breaks that cancellation: it measured ~2.3x worse in rms error on every family (gaussian, K = 1536:
//    4.87e-4 against 2.13e-4; offset N(3,1): 2.78e-4 against 1.20e-4). A half-precision s adds a 2^-11 error to a term
//    that nearly cancels, so s is float32.
//  * The cost is 40 bytes per 32 values instead of 36 (+11 %), and the block is 8-byte aligned.
//
// The product of a weight row and an activation row is then, per activation block b of 32 values:
//     Q8_0 weights (block = 32 values):   d_w * d_a * (sum_i qw_i * qa_i)
//     Q4_K weights (sub-block j of 32):   d*sc_j*d_a*(sum_i q_i*qa_i)  -  dmin*m_j*s_a
//     Q6_K weights (16-value sub-blocks): d*d_a*( sc_{2b} * sum_{i<16} q_i*qa_i + sc_{2b+1} * sum_{i>=16} q_i*qa_i )
// where all the sums of integers are exact (int32).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_OWN_HD __host__ __device__
#else
#define STRATA_OWN_HD
#endif

namespace strata::hy4_flash::own {

struct ActBlock {
    float d;
    float s;
    std::int8_t q[32];
};
static_assert(sizeof(ActBlock) == 40 && alignof(ActBlock) == 4, "the activation block is 40 bytes");

constexpr int kActBlock = 32;
/// A block whose largest magnitude is below this is flushed to zero (d = 0, s = 0, q = 0).
constexpr float kActFlush = 1e-30f;
constexpr std::size_t kActBlockBytes = sizeof(ActBlock);

/// Bytes of `rows` activation rows of `k` values; `k` must be a multiple of 32.
constexpr std::size_t act_row_bytes(std::int64_t k) { return static_cast<std::size_t>(k / kActBlock) * kActBlockBytes; }
constexpr std::size_t act_bytes(std::int64_t rows, std::int64_t k) { return static_cast<std::size_t>(rows) * act_row_bytes(k); }

/// round half away from zero, the one rounding the rule names.
STRATA_OWN_HD inline float round_half_away(float v) {
    return v >= 0.0f ? std::floor(v + 0.5f) : -std::floor(-v + 0.5f);
}

/// Host reference (also what the CPU rows use): quantise 32 floats by rule E. The integer sum is exact (int32), then one float multiply.
inline void quantize_act_block(const float* x, ActBlock* out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const bool live = amax >= kActFlush;   // below it the block is flushed to zero (see the rule)
    const float id = live ? 127.0f / amax : 0.0f;
    int sum_q = 0;
    for (int i = 0; i < 32; ++i) {
        float r = round_half_away(x[i] * id);
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        out->q[i] = static_cast<std::int8_t>(r);
        sum_q += static_cast<int>(r);
    }
    out->d = live ? amax / 127.0f : 0.0f;
    out->s = out->d * static_cast<float>(sum_q);
}

}  // namespace strata::hy4_flash::own
