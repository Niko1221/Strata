// SPDX-License-Identifier: MIT
// IQ2_XXS and IQ3_XXS expert rows for the Hy4.1 CPU miss path.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace hy4s {
namespace {

// Four sign groups and one scale share a word. Expand the seven stored
// signs of each group and recover the eighth sign by even parity.
inline __m256i sign_masks(__m256i word) {
    const auto bits = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(word, _mm256_set1_epi32(0x7f)),
                        _mm256_and_si256(_mm256_slli_epi32(word, 1), _mm256_set1_epi32(0x7f00))),
        _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(word, 2), _mm256_set1_epi32(0x7f0000)),
                        _mm256_and_si256(_mm256_slli_epi32(word, 3), _mm256_set1_epi32(0x7f000000))));
    auto parity = _mm256_xor_si256(bits, _mm256_srli_epi16(bits, 4));
    parity = _mm256_xor_si256(parity, _mm256_srli_epi16(parity, 2));
    parity = _mm256_xor_si256(parity, _mm256_srli_epi16(parity, 1));
    return _mm256_or_si256(bits, _mm256_and_si256(_mm256_slli_epi16(parity, 7), _mm256_set1_epi8(-128)));
}

template<int Bits, int Pair, int N>
inline void accumulate(__m512i (&sum)[N], __m512i codes, __m256i signs, __m256i scales,
                       const uint8_t* const* act, int off, const void* grid) {
    // A pair of 32-value groups fits one ZMM. The Q8_K quantizer never
    // emits -128, so the weight signs can be applied to the activation.
    const auto neg = static_cast<__mmask64>(_mm256_extract_epi64(signs, Pair));
    __m512i values;
    if constexpr (Bits == 2) {
        const auto idx = _mm256_extract_epi64(_mm512_cvtepi64_epi32(codes), Pair);
        values = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(idx)), grid, 8);
    } else {
        const auto idx = _mm512_extracti32x4_epi32(codes, Pair);
        values = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(idx), grid, 4);
    }
    // Four products fit a signed low word (4 * 127 * 62 < 32768).
    // The scale has a zero high word, so VNNI can multiply and add in one step.
    const auto group = _mm512_mask_mov_epi32(_mm512_set1_epi32(2 * Pair), 0xff00, _mm512_set1_epi32(2 * Pair + 1));
    const auto factor = _mm512_permutexvar_epi32(group, _mm512_castsi256_si512(scales));
    for (int i = 0; i < N; ++i) {
        auto a = _mm512_loadu_si512(act[i] + off + 64 * Pair);
        a = _mm512_mask_sub_epi8(a, neg, _mm512_setzero_si512(), a);
        const auto products = _mm512_dpbusd_epi32(_mm512_setzero_si512(), values, a);
        sum[i] = _mm512_dpwssd_epi32(sum[i], products, factor);
    }
}

// A group of tokens routed to this expert shares codebook lookups and signs.
// Each token keeps the original integer dot, FP32 lanes and reduction order.
template<int Bits, int N, __m256i (*Expand)(__m256i)>
#ifndef _MSC_VER
__attribute__((always_inline))
#endif
inline void dot_rows_impl(const uint8_t* w, const uint8_t* const* act, float* const* out, int rows, const void* grid) {
    constexpr int blocks = 1536 / 256;
    constexpr int weight_bytes = Bits == 2 ? 66 : 98;
    constexpr int act_bytes = 4 + 256 + 16 * 2;
    constexpr int ahead = 6;
    constexpr int row_bytes = blocks * weight_bytes;
    for (int row = 0; row < rows; ++row) {
        // Cold experts are larger than private caches. Keep the lookahead
        // inside the worker's row range, including the final 256-row slice.
        if (row + ahead < rows) {
            const auto* next = reinterpret_cast<const char*>(w + (row + ahead) * row_bytes);
            for (int off = 0; off < row_bytes; off += 64) _mm_prefetch(next + off, _MM_HINT_T0);
        }
        __m256 sum[N]{};
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* x = w + (row * blocks + b) * weight_bytes;
            uint16_t dw;
            std::memcpy(&dw, x, sizeof(dw));
            const auto codes = _mm512_loadu_si512(x + 2);
            __m256i words;
            if constexpr (Bits == 2) words = _mm512_cvtepi64_epi32(_mm512_srli_epi64(codes, 32));
            else words = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 66));
            const auto signs = Expand(words);
            const auto scales = _mm256_add_epi32(_mm256_slli_epi32(_mm256_srli_epi32(words, 28), 1), _mm256_set1_epi32(1));

            // One activation has a single integer dependency chain. Sum the
            // odd pairs separately before the original FP32 conversion.
            __m512i dot[N]{}, odd[N]{};
            auto& other = N == 1 ? odd : dot;
            accumulate<Bits, 0>(dot, codes, signs, scales, act, b * act_bytes + 4, grid);
            accumulate<Bits, 1>(other, codes, signs, scales, act, b * act_bytes + 4, grid);
            accumulate<Bits, 2>(dot, codes, signs, scales, act, b * act_bytes + 4, grid);
            accumulate<Bits, 3>(other, codes, signs, scales, act, b * act_bytes + 4, grid);
            for (int i = 0; i < N; ++i) {
                if constexpr (N == 1) dot[0] = _mm512_add_epi32(dot[0], odd[0]);
                float da;
                std::memcpy(&da, act[i] + b * act_bytes, sizeof(da));
                const float d = da * _cvtsh_ss(dw) * (Bits == 2 ? 0.125f : 0.25f);
                const auto lanes = _mm256_add_epi32(_mm512_castsi512_si256(dot[i]), _mm512_extracti32x8_epi32(dot[i], 1));
                sum[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes), _mm256_set1_ps(d), sum[i]);
            }
        }
        for (int i = 0; i < N; ++i) {
            const auto four = _mm_add_ps(_mm256_castps256_ps128(sum[i]), _mm256_extractf128_ps(sum[i], 1));
            const auto two = _mm_add_ps(four, _mm_movehl_ps(four, four));
            out[i][row] = _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 0x55)));
        }
    }
}

#if defined(__GNUC__) && !defined(_MSC_VER)
// Select the four 7-bit fields at offsets 0, 7, 14, 21 in each word.
// The affine matrix keeps bits 0..6 and replaces bit 7 with their parity.
// The calls below already require VNNI. Older VNNI parts can lack VBMI.
__attribute__((target("avx512vbmi,gfni")))
inline __m256i sign_masks_vbmi(__m256i word) {
    const auto bytes = _mm256_multishift_epi64_epi8(_mm256_set1_epi64x(0x352e2720150e0700LL), word);
    return _mm256_gf2p8affine_epi64_epi8(bytes, _mm256_set1_epi64x(0x010204081020407fLL), 0);
}

template<int Bits, int N>
__attribute__((target("avx512vbmi,gfni")))
void dot_rows_vbmi(const uint8_t* w, const uint8_t* const* act, float* const* out, int rows, const void* grid) {
    dot_rows_impl<Bits, N, sign_masks_vbmi>(w, act, out, rows, grid);
}
#endif

template<int Bits, int N>
void dot_rows(const uint8_t* w, const uint8_t* const* act, float* const* out, int rows, const void* grid) {
#if defined(__GNUC__) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("gfni")) {
        return dot_rows_vbmi<Bits, N>(w, act, out, rows, grid);
    }
#endif
    dot_rows_impl<Bits, N, sign_masks>(w, act, out, rows, grid);
}

// Split the four 7-bit groups into bytes. Put their four scale bits
// in bit 7 of each byte and transpose four bytes into eight bit pairs.
template <int S> inline __m512i move_bits(__m512i x, int mask) {
    auto d = _mm512_and_si512(_mm512_xor_si512(x, _mm512_srli_epi32(x, S)), _mm512_set1_epi32(mask));
    return _mm512_xor_si512(_mm512_xor_si512(x, d), _mm512_slli_epi32(d, S));
}
inline __m512i panel_signs(__m512i x) {
    const auto sel = [](__m512i x, int mask) { return _mm512_and_si512(x, _mm512_set1_epi32(mask)); };
    auto y = _mm512_or_si512(sel(x, 0x8000007f), sel(_mm512_slli_epi32(x, 1), 0x00007f00));
    y = _mm512_or_si512(y, sel(_mm512_slli_epi32(x, 2), 0x007f0000));
    y = _mm512_or_si512(y, sel(_mm512_slli_epi32(x, 3), 0x7f000000));
    y = _mm512_or_si512(y, sel(_mm512_srli_epi32(x, 21), 0x00000080));
    y = _mm512_or_si512(y, sel(_mm512_srli_epi32(x, 14), 0x00008000));
    y = _mm512_or_si512(y, sel(_mm512_srli_epi32(x, 7), 0x00800000));
    y = move_bits<3>(y, 0x0a0a0a0a);
    y = move_bits<6>(y, 0x00cc00cc);
    y = move_bits<12>(y, 0x0000f0f0);
    return move_bits<8>(y, 0x0000ff00);
}

template <bool Q2, bool Stream> void pack_rows(const uint8_t* src, uint8_t* dst) {
    auto store = [](uint8_t* p, __m512i v) {
        if constexpr (Stream) _mm512_stream_si512(reinterpret_cast<__m512i*>(p), v);
        else _mm512_storeu_si512(p, v);
    };
    constexpr int blocks = 1536 / 256;
    constexpr int bb = Q2 ? 66 : 98;
    constexpr int sb = Q2 ? 64 : 128;
    constexpr int tb = 576 + 8 * sb;
    const auto offsets =
        _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(bb * blocks));
    for (int i = 0; i < 1536; i += 16) {
        for (int b = 0; b < blocks; b++) {
            const auto* p = src + (i * blocks + b) * bb;
            auto read = [&](int at) { return _mm512_i32gather_epi32(offsets, p + at, 1); };
            auto* out = dst + (i / 16 * blocks + b) * tb;
            // Preserve put_unit for all 16-bit inputs, including denormals and exponent 31.
            auto h = read(0);
            auto mag = _mm512_and_si512(h, _mm512_set1_epi32(0x7fff));
            auto bits = _mm512_add_epi32(_mm512_slli_epi32(mag, 13), _mm512_set1_epi32((112 - (Q2 ? 3 : 2)) << 23));
            auto sub = _mm512_mul_ps(_mm512_cvtepi32_ps(mag), _mm512_set1_ps(Q2 ? 0x1p-27f : 0x1p-26f));
            bits = _mm512_mask_mov_epi32(bits, _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(1024)), _mm512_castps_si512(sub));
            bits = _mm512_or_si512(bits, _mm512_slli_epi32(_mm512_and_si512(h, _mm512_set1_epi32(0x8000)), 16));
            store(out, bits);
            for (int j = 0; j < 8; ++j) {
                const auto a = read(2 + 8 * j);
                const auto c = read(6 + 8 * j);
                if constexpr (Q2) {
                    store(out + 576 + j * sb, a);
                    store(out + 64 + j * 64, panel_signs(c));
                } else {
                    const auto k = _mm512_set1_epi32(0x00ff00ff);
                    auto lo = _mm512_packus_epi16(_mm512_and_si512(a, k), _mm512_and_si512(c, k));
                    auto hi = _mm512_packus_epi16(_mm512_srli_epi16(a, 8), _mm512_srli_epi16(c, 8));
                    const auto sh = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
                    store(out + 576 + j * sb, _mm512_shuffle_epi8(lo, sh));
                    store(out + 640 + j * sb, _mm512_shuffle_epi8(hi, sh));
                    store(out + 64 + j * 64, panel_signs(read(66 + 4 * j)));
                }
            }
        }
    }
}

}  // namespace

void iq_dot_vnni(bool iq2, const uint8_t* w, const uint8_t* act, float* out, int rows, const void* grid) {
    if (iq2) dot_rows<2, 1>(w, &act, &out, rows, grid);
    else dot_rows<3, 1>(w, &act, &out, rows, grid);
}

void iq_multi_vnni(bool iq2, const uint8_t* w, const uint8_t* const* act, float* const* out,
                   int rows, const void* grid, int n) {
    auto run = [&]<int N>() {
        if (iq2) dot_rows<2, N>(w, act, out, rows, grid);
        else dot_rows<3, N>(w, act, out, rows, grid);
    };
    switch (n) {
        case 2: return run.template operator()<2>();
        case 3: return run.template operator()<3>();
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        default:
            for (int i = 0; i < n; ++i) iq_dot_vnni(iq2, w, act[i], out[i], rows, grid);
    }
}

void iq_pack_avx512(bool iq2, const uint8_t* src, uint8_t* dst) {
    // Each destination is a complete slab of 64-byte cache lines. The GPU
    // reads it next. Publish all streaming stores before the worker returns.
    if ((reinterpret_cast<uintptr_t>(dst) & 63) == 0) {
        if (iq2) pack_rows<true, true>(src, dst);
        else pack_rows<false, true>(src, dst);
        _mm_sfence();
    } else {
        if (iq2) pack_rows<true, false>(src, dst);
        else pack_rows<false, false>(src, dst);
    }
}

// Range reduction leaves |r| < 0.347. For |z| <= 32, degree six
// has a Taylor remainder below 2e-7. The split into k and r and
// the rounded coefficients and FMAs keep relative error below 2e-6.
namespace {
inline __m512 interval_exp(__m512 z) {
    const auto c = [](float v) { return _mm512_set1_ps(v); };
    const auto k = _mm512_roundscale_ps(_mm512_mul_ps(z, c(1.4426950408889634f)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto r = _mm512_fnmadd_ps(k, c(0.6931471805599453f), z);
    auto v = _mm512_fmadd_ps(r, c(1.f / 720), c(1.f / 120));
    v = _mm512_fmadd_ps(r, v, c(1.f / 24));
    v = _mm512_fmadd_ps(r, v, c(1.f / 6));
    v = _mm512_fmadd_ps(r, v, c(0.5f));
    v = _mm512_fmadd_ps(r, v, c(1.f));
    v = _mm512_fmadd_ps(r, v, c(1.f));
    return _mm512_scalef_ps(v, k);
}

}  // namespace

// This is a filter for Q8_K, never a float activation. At |gate| <= 32
// the denominator stays normal. One Newton step squares the rcp14
// error. Allow 1e-5 relative error per value, including the scalar expf
// and rounding. A scaled magnitude can move by < 127 * 2.1e-5, less
// than 1/256. Recompute all possible maxima (including opposite-sign
// ties) and all possible half-integer crossings. Tiny underflows cannot
// reach a decision boundary with |up| <= 2^30 and peak >= 2^-30.
bool iq_q8k_interior(const float* g, const float* u, float lim, float* x, uint16_t* refine) {
    if (_MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST) return false;
    const auto c = [](float v) { return _mm512_set1_ps(v); };
    __m512 amax = _mm512_setzero_ps();
    for (int j = 0; j < 256; j += 16) {
        auto gate = _mm512_loadu_ps(g + j);
        auto up = _mm512_loadu_ps(u + j);
        __mmask16 valid = _mm512_cmp_ps_mask(_mm512_abs_ps(gate), c(32.f), _CMP_LE_OQ);
        valid &= _mm512_cmp_ps_mask(_mm512_abs_ps(up), c(0x1p30f), _CMP_LE_OQ);
        if (valid != 0xffff) return false;
        if (lim > 0) {
            gate = _mm512_min_ps(gate, c(lim));
            up = _mm512_max_ps(c(-lim), _mm512_min_ps(up, c(lim)));
        }
        const auto h = interval_exp(_mm512_sub_ps(c(0.f), gate));
        const auto den = _mm512_add_ps(h, c(1.f));
        const auto inv = _mm512_rcp14_ps(den);
        const auto rcp = _mm512_fmadd_ps(inv, _mm512_fnmadd_ps(inv, den, c(1.f)), inv);
        const auto y = _mm512_mul_ps(up, _mm512_mul_ps(gate, rcp));
        _mm512_storeu_ps(x + j, y);
        amax = _mm512_max_ps(amax, _mm512_abs_ps(y));
    }
    const float peak = _mm512_reduce_max_ps(amax);
    if (!(peak >= 0x1p-30f)) return false;
    const auto scale = c(127.f / peak);
    constexpr float guard = 1.f / 256;
    for (int j = 0; j < 16; ++j) {
        const auto q = _mm512_mul_ps(_mm512_abs_ps(_mm512_loadu_ps(x + 16 * j)), scale);
        const auto n = _mm512_roundscale_ps(q, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const auto err = _mm512_abs_ps(_mm512_sub_ps(q, n));
        refine[j] = _mm512_cmp_ps_mask(q, c(127.f - guard), _CMP_GE_OQ) |
                    _mm512_cmp_ps_mask(err, c(0.5f - guard), _CMP_GE_OQ);
    }
    return true;
}

}  // namespace hy4s
