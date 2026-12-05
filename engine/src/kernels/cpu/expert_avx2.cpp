// src/kernels/cpu/expert_avx2.cpp - a REAL (not test-only) Q2_0 expert kernel for the canonical pack,
// for CPUs with AVX2 + FMA + F16C but no AVX-512VNNI/VBMI (issue #7295's hardware gap: this file's
// whole reason to exist is a machine like the one that found it, a Xeon E5-2696 v4 - Haswell-class
// AVX2, no AVX-512 at all).
//
// WHY THIS IS NOT ALREADY SOLVED BY q2_avx2.cpp.  That file already has a real AVX2 Q2_0 row kernel
// (`q2_0_gguf_rows_multi_avx2`) and activation quantizer (`act_quant_q8_1_avx2`) - but for the NATIVE
// pack's GGUF row layout (scale+codes together, one 18-byte block at a time, row = N contiguous
// blocks). The canonical pack's blob (tools/pack_layer.py) is laid out differently: codes and scales
// live in SEPARATE planes (`O_GU_CODES`/`O_GU_SCALES`/`O_D_CODES`/`O_D_SCALES`, expert.hpp), which is
// what `expert.cpp`'s `s2_expert_vnni_q` reads. That file, despite its "the 256-bit kernel" comment
// suggesting an AVX2-width fallback, is **AVX-512 end to end**: `block_dot` uses
// `_mm256_dpbusd_epi32`, which is AVX-512-VNNI's VL (256-bit) form, not plain AVX2 - it still faults
// on a CPU without AVX-512VNNI/VL. `cpu_require_expert_support()` has therefore always required
// AVX-512-VNNI/VBMI for the canonical pack, with nothing in between that and the scalar
// oracle (`expert_scalar.cpp`, deliberately far too slow to serve with, STRATA_UNSAFE_SCALAR_EXPERTS).
//
// This file closes that gap: `row_dot_avx2` below is `expert.cpp`'s `row_dot` with its unpack/dot
// swapped for q2_avx2.cpp's genuinely-AVX2 ones (`unpack64`/`dot4`, maddubs+madd in place of VNNI's
// dpbusd - one more uop, no different sums, per q2_avx2.cpp's own comment) - same identity, same
// per-32-chunk scale split, same correction term, just no instruction newer than Haswell (2013).
// `s2_expert_avx2_q` is `s2_expert_vnni_q` with that swap, nothing else changed: same blob offsets,
// same SiLU-on-gate convention, same two activation-quantization points.
//
// `h2f`/`unpack64` are COPIED from q2_avx2.cpp rather than shared across the TU boundary (matching
// this file's own existing pattern - see expert_scalar.cpp's `h2f` copy note): both are tiny, and a
// shared one would mean a cross-TU call for a handful of instructions inlined everywhere else.
#include "strata/kernels/cpu/expert.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

// 16 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)) -> 64 codes in value order, two 32-byte
// vectors. Byte for byte q2_avx2.cpp's own `unpack64`.
inline void unpack64(const uint8_t* codes, __m256i& lo, __m256i& hi) {
    const __m128i b = _mm_loadu_si128((const __m128i*) codes);
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i c0 = _mm_and_si128(b, m3);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
    const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);   // bytes 0..7
    const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);   // bytes 8..15
    lo = _mm256_set_m128i(_mm_unpackhi_epi16(a0, a1), _mm_unpacklo_epi16(a0, a1));  // values 0..31
    hi = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1), _mm_unpacklo_epi16(b0, b1));  // values 32..63
}

// 32 codes (0..3) against 32 int8 activations, one int32 lane per 8 pairs: maddubs (u8 x i8 -> i16,
// saturating, but a pair is at most 2*3*127 so it never does) then madd against all-ones to widen to
// i32 - AVX2's two-uop substitute for AVX-512-VNNI's one-uop `vpdpbusd` (q2_avx2.cpp's own `dot4`,
// STRATA_ROWS_VNNI=0 form; this file never takes the VNNI one, since AVX-VNNI is Alder Lake+ and a
// machine that has it also has AVX-512 on every shipped CPU so far - nothing to gain from it here).
inline __m256i dot4(__m256i codes, __m256i act) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(codes, act), _mm256_set1_epi16(1));
}

inline float hsum_ps(__m256 v) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_hadd_ps(_mm_hadd_ps(s, s), s));
}

/// `expert.cpp`'s `row_dot`, same identity (`sum_j (c_j-1) d_w xhat_j d_x = d_w*(d_x*sum(c*xhat) -
/// d_x*sum(xhat))`, split per 32-value activation chunk), same reduction (one running `__m256`
/// accumulator for the whole row, reduced once at the end - reducing per 64-weight block cost more
/// than the dot products, per that file's own comment, and the same holds here).
inline float row_dot_avx2(const uint8_t* codes, const uint8_t* scales, const ActQ& a, int nblocks) {
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.f;
    for (int b = 0; b < nblocks; ++b) {
        const float d = h2f(scales + 2 * b);
        __m256i lo, hi;
        unpack64(codes + b * 16, lo, hi);
        const __m256i s0 = dot4(lo, _mm256_loadu_si256((const __m256i*) (a.q + b * QK)));
        const __m256i s1 = dot4(hi, _mm256_loadu_si256((const __m256i*) (a.q + b * QK + QKA)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale[2 * b]), _mm256_cvtepi32_ps(s0), acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale[2 * b + 1]), _mm256_cvtepi32_ps(s1), acc);
        corr += d * (a.hx[2 * b] + a.hx[2 * b + 1]);
    }
    return hsum_ps(acc) - corr;
}

}  // namespace

void s2_expert_avx2_q(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws) {
    for (int r = 0; r < FF; ++r) {
        const float g = row_dot_avx2(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                                     blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, a1, SC_GU);
        const float u = row_dot_avx2(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                                     blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, a1, SC_GU);
        // SiLU on the gate, multiplied by up - s2_expert_vnni_q's own convention (docs/semantics.md).
        ws.ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    act_quant_q8_1_avx2(ws.ff, FF, ws.a2);
    for (int r = 0; r < H; ++r)
        out[r] = row_dot_avx2(blob + O_D_CODES + (size_t) r * ROW_D,
                              blob + O_D_SCALES + (size_t) r * SC_D * 2, ws.a2, SC_D);
}

}  // namespace strata::kernels::cpu
