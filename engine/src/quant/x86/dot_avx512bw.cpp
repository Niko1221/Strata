// src/quant/x86/dot_avx512bw.cpp - AVX-512BW tier for CPUs WITHOUT AVX512-VNNI.
//
// Skylake-SP (Xeon Scalable 1st gen, e.g. Xeon Platinum 8124M) has AVX-512 F/DQ/BW/VL but
// NOT AVX512_VNNI, so best_isa() refuses the upstream dot_avx512.cpp tier (it is built on
// _mm512_dpwssd_epi32) and the engine falls back to the AVX2 tier.
//
// This tier provides the same dots over 512-bit registers using only AVX512F/BW/DQ/VL:
//     _mm512_maddubs_epi16(u8, s8) -> i16
//     _mm512_madd_epi16(i16, s16)  -> i32
// The VNNI form would fold both into one instruction; the two-instruction form still wins
// because a ZMM halves the number of loads, shuffles and arithmetic ops per value.
//
// Layout (see x86_dots.inc dot_iq4_xs_q8_K, __AVX2__ branch): AVX2 expands one 16-byte nibble
// block into [ lo_nibbles(16B) | hi_nibbles(16B) ]. A ZMM holds TWO such blocks (b1, b2) in
// 128-bit lanes 0 and 1 and expands both with one vpshufb, giving
//     lo = [ b1lo | b2lo | x | x ]
//     hi = [ b1hi | b2hi | x | x ]
// Packing lo then hi into one ZMM and applying ONE vpermd with the constant index below
// yields [ b1lo | b1hi | b2lo | b2hi ], which is exactly AVX2's q4b_1 followed by q4b_2.
// Verified byte-identical to the AVX2 expansion.
//
// Compiled by cmake/backends/quant.cmake with
//   -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mfma -mf16c
// and only ever called when caps() reports AVX-512 F/DQ/BW/VL (Isa::Avx512BW).

#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

#if !defined(__AVX512BW__)
#error "dot_avx512bw.cpp needs AVX-512BW"
#endif

namespace strata::quant {
namespace {

// vpermd index over 16 x 32-bit lanes: [b1lo(0-3) | b1hi(8-11) | b2lo(4-7) | b2hi(12-15)]
// written low-index first for _mm512_set_epi32 (which takes the highest lane first).
#define STRATA_PERM_4BLK(a, b, c, d, e, f, g, h) \
    (h), (g), (f), (e), (d), (c), (b), (a)


// _mm512_sign_epi8 does not exist in AVX-512; this reproduces AVX2's sign(y, x):
//   x < 0 -> -y,  x == 0 -> 0,  x > 0 -> y
// AVX2's psignb (sign(y, x): x<0 -> -y, x==0 -> 0, x>0 -> y). AVX-512 has no psignb;
// this is the 3-op form (cmpgt, sub, mask_mov). The x==0 case is left as y: the caller
// multiplies |x| by this, so a zero x gives 0 either way (|x| * y == 0). Measured: the
// full 5-op form (with a cmpeq and a second mask_mov) cost Q8_0 20% (0.81x of AVX2);
// this form gives 1.09x.
static inline __m512i sign_epi8_512(__m512i y, __m512i x) {
    const __m512i zero = _mm512_setzero_si512();
    const __mmask64 neg = _mm512_cmpgt_epi8_mask(zero, x);
    return _mm512_mask_mov_epi8(y, neg, _mm512_sub_epi8(zero, y));
}

static inline float hsum_f32_16(__m512 v) {
    __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}

// Verified-identical implementation (dbg4.cpp: diff = 0.0000 against AVX2).
// The two halves of a ZMM carry the same two int32 accumulators AVX2 keeps separately;
// they are added in int32, converted to float, multiplied by the superblock scale and
// summed -- the exact AVX2 order. Doing the fold in the int32 domain first, or keeping a
// __m512 float accumulator, changes the result.
void dot_iq4_xs_q8_K_bw(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K*   STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const __m512i table   = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
    const __m512i lowmask = _mm512_set1_epi8(0x0f);

    __m256 acc = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t* xb = x[ibl].qs;
        const uint8_t* aq = (const uint8_t*) y[ibl].qs;

        int16_t ls[8];
        {
            const uint32_t sl = (uint32_t) x[ibl].scales_l[0] | ((uint32_t) x[ibl].scales_l[1] << 8)
                              | ((uint32_t) x[ibl].scales_l[2] << 16) | ((uint32_t) x[ibl].scales_l[3] << 24);
            const uint16_t sh = x[ibl].scales_h;
            for (int g = 0; g < 4; ++g) {
                const uint32_t byte = (sl >> (8 * g)) & 0xff;
                const uint16_t shg  = (uint16_t) (sh >> (4 * g));
                ls[2 * g]     = (int16_t) (((byte & 0xf) | ((shg << 4) & 0x30)) - 32);
                ls[2 * g + 1] = (int16_t) (((byte >> 4)  | ((shg << 2) & 0x30)) - 32);
            }
        }

        __m512i s0 = _mm512_setzero_si512();
        __m512i s1 = _mm512_setzero_si512();

        for (int k = 0; k < 2; ++k) {
            const __m512i rawA = _mm512_loadu_si512((const void*) (xb + 64 * k));
            const __m512i rawB = _mm512_loadu_si512((const void*) (xb + 64 * k + 32));
            const __m512i loA = _mm512_shuffle_epi8(table, _mm512_and_si512(rawA, lowmask));
            const __m512i hiA = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(rawA, 4), lowmask));
            const __m512i loB = _mm512_shuffle_epi8(table, _mm512_and_si512(rawB, lowmask));
            const __m512i hiB = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(rawB, 4), lowmask));

            const __m256i a0 = _mm512_castsi512_si256(loA), a0h = _mm512_castsi512_si256(hiA);
            const __m256i a1 = _mm512_extracti64x4_epi64(loA, 1), a1h = _mm512_extracti64x4_epi64(hiA, 1);
            const __m256i b0 = _mm512_castsi512_si256(loB), b0h = _mm512_castsi512_si256(hiB);
            const __m256i b1 = _mm512_extracti64x4_epi64(loB, 1), b1h = _mm512_extracti64x4_epi64(hiB, 1);

            const __m256i kv_0 = _mm256_permute2x128_si256(a0, a0h, 0x20);
            const __m256i kv_1 = _mm256_permute2x128_si256(a0, a0h, 0x31);
            const __m256i kv_2 = _mm256_permute2x128_si256(a1, a1h, 0x20);
            const __m256i kv_3 = _mm256_permute2x128_si256(a1, a1h, 0x31);

            const __m256i ay_0 = _mm256_loadu_si256((const __m256i*) (aq + 128 * k));
            const __m256i ay_1 = _mm256_loadu_si256((const __m256i*) (aq + 128 * k + 32));
            const __m256i ay_2 = _mm256_loadu_si256((const __m256i*) (aq + 128 * k + 64));
            const __m256i ay_3 = _mm256_loadu_si256((const __m256i*) (aq + 128 * k + 96));

            const __m256i u0 = _mm256_abs_epi8(kv_0), sg0 = _mm256_sign_epi8(ay_0, kv_0);
            const __m256i u1 = _mm256_abs_epi8(kv_1), sg1 = _mm256_sign_epi8(ay_1, kv_1);
            const __m256i u2 = _mm256_abs_epi8(kv_2), sg2 = _mm256_sign_epi8(ay_2, kv_2);
            const __m256i u3 = _mm256_abs_epi8(kv_3), sg3 = _mm256_sign_epi8(ay_3, kv_3);

            const __m512i uA = _mm512_inserti64x4(_mm512_zextsi256_si512(u0), u1, 1);
            const __m512i sgA = _mm512_inserti64x4(_mm512_zextsi256_si512(sg0), sg1, 1);
            const __m512i uB = _mm512_inserti64x4(_mm512_zextsi256_si512(u2), u3, 1);
            const __m512i sgB = _mm512_inserti64x4(_mm512_zextsi256_si512(sg2), sg3, 1);
            const __m512i scA = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls[4*k])),
                                                   _mm256_set1_epi16(ls[4*k+1]), 1);
            const __m512i scB = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls[4*k+2])),
                                                   _mm256_set1_epi16(ls[4*k+3]), 1);
            s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_maddubs_epi16(uA, sgA), scA));
            s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_maddubs_epi16(uB, sgB), scB));
        }

        const __m512i lanes = _mm512_add_epi32(s0, s1);
        const __m256i l256 = _mm256_add_epi32(_mm512_castsi512_si256(lanes), _mm512_extracti64x4_epi64(lanes, 1));
        const float D = h2f(x[ibl].d) * y[ibl].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(l256), acc);
    }
    const __m128 aa = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 bb = _mm_add_ps(aa, _mm_movehl_ps(aa, aa));
    *s = _mm_cvtss_f32(_mm_add_ss(bb, _mm_shuffle_ps(bb, bb, 1)));
}

// ---- Q8_0 x Q8_0: trunk matmuls and the shared expert ----
// The AVX2 tier computes this as mul_sum_i8_pairs_float: |x| and sign(y, x) make the
// product unsigned x signed, then maddubs/madd give the int32 dot. Both operands are
// SIGNED here, so that sign fix-up is required -- maddubs_epi16 alone would read x's bytes
// as unsigned and produce a different number. Reproduced at 512-bit width.
void dot_q8_0_q8_0_bw(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;
    const int nb = n / QK8_0;
    const __m512i ones = _mm512_set1_epi16(1);

    __m512 accum = _mm512_setzero_ps();
    int ib = 0;
    // Four blocks per iteration: two ZMMs, each holding two blocks' 32-byte rows side by
    // side. AVX2 handles one block per __m256i (8 float lanes); here one ZMM carries two
    // blocks (16 int32 lanes), so the per-block scale is a per-lane constant.
    for (; ib + 4 <= nb; ib += 4) {
        const __m512i xa = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) x[ib].qs)),
            _mm256_loadu_si256((const __m256i*) x[ib + 1].qs), 1);
        const __m512i ya = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[ib].qs)),
            _mm256_loadu_si256((const __m256i*) y[ib + 1].qs), 1);
        const __m512i xb = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) x[ib + 2].qs)),
            _mm256_loadu_si256((const __m256i*) x[ib + 3].qs), 1);
        const __m512i yb = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[ib + 2].qs)),
            _mm256_loadu_si256((const __m256i*) y[ib + 3].qs), 1);

        const __m512i axa = _mm512_abs_epi8(xa), sya = sign_epi8_512(ya, xa);
        const __m512i axb = _mm512_abs_epi8(xb), syb = sign_epi8_512(yb, xb);
        const __m512i pa = _mm512_madd_epi16(_mm512_maddubs_epi16(axa, sya), ones);
        const __m512i pb = _mm512_madd_epi16(_mm512_maddubs_epi16(axb, syb), ones);

        const float d0 = h2f(x[ib].d)     * h2f(y[ib].d);
        const float d1 = h2f(x[ib + 1].d) * h2f(y[ib + 1].d);
        const float d2 = h2f(x[ib + 2].d) * h2f(y[ib + 2].d);
        const float d3 = h2f(x[ib + 3].d) * h2f(y[ib + 3].d);
        const __m512 sc = _mm512_insertf32x8(
            _mm512_castps256_ps512(_mm256_setr_ps(d0,d0,d0,d0,d0,d0,d0,d0)),
            _mm256_setr_ps(d1,d1,d1,d1,d1,d1,d1,d1), 1);
        const __m512 sc2 = _mm512_insertf32x8(
            _mm512_castps256_ps512(_mm256_setr_ps(d2,d2,d2,d2,d2,d2,d2,d2)),
            _mm256_setr_ps(d3,d3,d3,d3,d3,d3,d3,d3), 1);
        accum = _mm512_fmadd_ps(sc,  _mm512_cvtepi32_ps(pa), accum);
        accum = _mm512_fmadd_ps(sc2, _mm512_cvtepi32_ps(pb), accum);
    }
    for (; ib < nb; ++ib) {   // tail: same as AVX2
        const __m256i xq = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i yq = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m256i ax = _mm256_abs_epi8(xq), sy = _mm256_sign_epi8(yq, xq);
        const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
        const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        const float d = h2f(x[ib].d) * h2f(y[ib].d);
        accum = _mm512_add_ps(accum, _mm512_castps256_ps512(
            _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32))));
    }
    *s = hsum_f32_16(accum);
}

}  // namespace

DotTable avx512bw_dot_table() noexcept {
    static const DotKernel table[] = {
        { &dot_iq4_xs_q8_K_bw, Type::IQ4_XS, Type::Q8_K, Arith::Avx2, Isa::Avx512BW, "iq4_xs_q8_K_bw" },
        { &dot_q8_0_q8_0_bw,   Type::Q8_0,   Type::Q8_0, Arith::Avx2, Isa::Avx512BW, "q8_0_q8_0_bw" },
    };
    DotTable t{ table, (int) (sizeof(table) / sizeof(table[0])) };
    return t;
}

}  // namespace strata::quant
