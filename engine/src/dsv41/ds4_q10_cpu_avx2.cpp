// Strata cleanroom Q1_0 (GGUF type 41) AVX2 CPU kernel (compiled with AVX2/FMA/F16C in its own TU).
// Wave 2: 16x128-bit vector weight loads + 4x4 in-register transpose + AVX2-vectorized LUT builder
// + 16-row split-byte 4-bit vpshufb LUT + exact scalar FP32 order (0 bit diffs vs scalar).
#include "ds4_q10_cpu.hpp"

#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DS4_Q10_HAS_AVX2_TU 1
#endif

namespace strata::ds4::gguf {

#if defined(DS4_Q10_HAS_AVX2_TU)
namespace {

inline float fp16_to_f32_avx2(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int32_t popcnt32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<int32_t>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
}

inline int32_t hsum_epi64_sad(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i s = _mm_add_epi64(lo, hi);
    const __m128i s2 = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return _mm_cvtsi128_si32(s2);
}

// AVX2-vectorized 16-entry split-byte LUT builder for 4 int8 activations (q0, q1, q2, q3):
// Computes all 16 signed int16 sums in 1 vector add and splits into lo[16] + hi[16] in 4 vector ops.
inline void build_nib4_lut_avx2(const int8_t* q, uint8_t* lo_out, int8_t* hi_out) noexcept {
    const int16_t q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    const int16_t a0 = static_cast<int16_t>(-q0 - q1);
    const int16_t a1 = static_cast<int16_t>(q0 - q1);
    const int16_t a2 = static_cast<int16_t>(-q0 + q1);
    const int16_t a3 = static_cast<int16_t>(q0 + q1);
    const int16_t b0 = static_cast<int16_t>(-q2 - q3);
    const int16_t b1 = static_cast<int16_t>(q2 - q3);
    const int16_t b2 = static_cast<int16_t>(-q2 + q3);
    const int16_t b3 = static_cast<int16_t>(q2 + q3);

    const __m128i a_lo = _mm_setr_epi16(a0, a1, a2, a3, a0, a1, a2, a3);
    const __m256i va = _mm256_broadcastsi128_si256(a_lo);
    const __m256i vb = _mm256_setr_epi16(
        b0, b0, b0, b0, b1, b1, b1, b1,
        b2, b2, b2, b2, b3, b3, b3, b3);
    const __m256i s = _mm256_add_epi16(va, vb);
    // Split low bytes [0,2,4,6,8,10,12,14] and high bytes [1,3,5,7,9,11,13,15] in each 128-bit lane
    const __m256i sh_lohi = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i lh = _mm256_shuffle_epi8(s, sh_lohi);
    // Reorder qwords: [lo_0..7, lo_8..15 | hi_0..7, hi_8..15]
    const __m256i p = _mm256_permute4x64_epi64(lh, _MM_SHUFFLE(3, 1, 2, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(lo_out), _mm256_castsi256_si128(p));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(hi_out), _mm256_extracti128_si256(p, 1));
}

// Transpose 4 rows x 16 bytes (each row has 4 uint32 sub-blocks g=0..3) into 4 __m128i vectors
// where out[g] = [row0.sub(g), row1.sub(g), row2.sub(g), row3.sub(g)].
// Uses 4 vector loads + 8 unpack ops (replaces 16 scalar loads + 12 vpinsrd!).
inline void load_transpose_4x4_u32(const uint8_t* p, size_t rb, size_t rb2, size_t rb3, __m128i out[4]) noexcept {
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + rb));
    const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + rb2));
    const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + rb3));
    const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
    const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
    const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
    const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
    out[0] = _mm_unpacklo_epi64(t0, t2);
    out[1] = _mm_unpackhi_epi64(t0, t2);
    out[2] = _mm_unpacklo_epi64(t1, t3);
    out[3] = _mm_unpackhi_epi64(t1, t3);
}

struct LutView {
    const float* dx;
    const uint8_t* lut;
    const uint8_t* raw;
};

inline LutView view_lut(const void* buf, int n) noexcept {
    const auto* base = static_cast<const uint8_t*>(buf);
    const size_t nsb = static_cast<size_t>(n / kQ80BlockElems);
    const size_t dx_bytes = ((nsb * sizeof(float)) + 63u) & ~size_t{63u};
    LutView v;
    v.dx = reinterpret_cast<const float*>(base + 64u);
    v.lut = base + 64u + dx_bytes;
    v.raw = v.lut + nsb * 256u;
    return v;
}

template <int TC>
inline void q10_rows16_lut_tc(const uint8_t* w_base, size_t rb, int nb,
                              const LutView* lv, float* const* out_t, int r) noexcept {
    const __m256i sh_tr = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    const uint8_t* w0 = w_base;
    const uint8_t* w4 = w_base + 4u * rb;
    const uint8_t* w8 = w_base + 8u * rb;
    const uint8_t* w12 = w_base + 12u * rb;
    const size_t rb2 = rb + rb;
    const size_t rb3 = rb2 + rb;

    __m256 acc0[TC], acc1[TC];
    for (int t = 0; t < TC; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const size_t boff = static_cast<size_t>(b) * kQ10BlockBytes;
        const uint8_t* p0 = w0 + boff;
        const uint8_t* p4 = w4 + boff;
        const uint8_t* p8 = w8 + boff;
        const uint8_t* p12 = w12 + boff;

        if (b + 4 < nb) {
            constexpr size_t kPf = 4u * kQ10BlockBytes;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + rb + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + rb2 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p0 + rb3 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p4 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p4 + rb + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p4 + rb2 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p4 + rb3 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p8 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p8 + rb + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p8 + rb2 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p8 + rb3 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p12 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p12 + rb + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p12 + rb2 + kPf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p12 + rb3 + kPf), _MM_HINT_T0);
        }

        // Convert 16 block fp16 scales dw[0..15] to two __m256 vectors.
        const __m128i dwh0 = _mm_setr_epi16(
            static_cast<short>(rd_u16(p0)),
            static_cast<short>(rd_u16(p0 + rb)),
            static_cast<short>(rd_u16(p0 + rb2)),
            static_cast<short>(rd_u16(p0 + rb3)),
            static_cast<short>(rd_u16(p4)),
            static_cast<short>(rd_u16(p4 + rb)),
            static_cast<short>(rd_u16(p4 + rb2)),
            static_cast<short>(rd_u16(p4 + rb3)));
        const __m128i dwh1 = _mm_setr_epi16(
            static_cast<short>(rd_u16(p8)),
            static_cast<short>(rd_u16(p8 + rb)),
            static_cast<short>(rd_u16(p8 + rb2)),
            static_cast<short>(rd_u16(p8 + rb3)),
            static_cast<short>(rd_u16(p12)),
            static_cast<short>(rd_u16(p12 + rb)),
            static_cast<short>(rd_u16(p12 + rb2)),
            static_cast<short>(rd_u16(p12 + rb3)));
        const __m256 dw0 = _mm256_cvtph_ps(dwh0);
        const __m256 dw1 = _mm256_cvtph_ps(dwh1);

        // Load all 16 rows' full 16-byte qs[16] with 16 vector loads and transpose 4x4 per group of 4 rows.
        __m128i q0[4], q4[4], q8[4], q12[4];
        load_transpose_4x4_u32(p0 + 2, rb, rb2, rb3, q0);
        load_transpose_4x4_u32(p4 + 2, rb, rb2, rb3, q4);
        load_transpose_4x4_u32(p8 + 2, rb, rb2, rb3, q8);
        load_transpose_4x4_u32(p12 + 2, rb, rb2, rb3, q12);

        for (int g = 0; g < 4; ++g) {
            const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0[g]), q8[g], 1);
            const __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q4[g]), q12[g], 1);
            const __m256i t0 = _mm256_shuffle_epi8(v0, sh_tr);
            const __m256i t1 = _mm256_shuffle_epi8(v1, sh_tr);
            const __m256i B01 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(t0, t1), _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i B23 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(t0, t1), _MM_SHUFFLE(3, 1, 2, 0));

            const __m256i n02 = _mm256_and_si256(B01, mask0f);
            const __m256i n13 = _mm256_and_si256(_mm256_srli_epi16(B01, 4), mask0f);
            const __m256i n46 = _mm256_and_si256(B23, mask0f);
            const __m256i n57 = _mm256_and_si256(_mm256_srli_epi16(B23, 4), mask0f);

            const int sb = b * 4 + g;
            const size_t loff = static_cast<size_t>(sb) * 256u;

            for (int t = 0; t < TC; ++t) {
                const uint8_t* lt = lv[t].lut + loff;
                const __m256i l_lo_02 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 0));
                const __m256i l_hi_02 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 32));
                const __m256i l_lo_13 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 64));
                const __m256i l_hi_13 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 96));
                const __m256i l_lo_46 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 128));
                const __m256i l_hi_46 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 160));
                const __m256i l_lo_57 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 192));
                const __m256i l_hi_57 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lt + 224));

                const __m256i hi_sum = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(l_hi_02, n02), _mm256_shuffle_epi8(l_hi_13, n13)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(l_hi_46, n46), _mm256_shuffle_epi8(l_hi_57, n57)));
                const __m128i hi_128 = _mm_add_epi8(_mm256_castsi256_si128(hi_sum), _mm256_extracti128_si256(hi_sum, 1));
                const __m256i hi16 = _mm256_slli_epi16(_mm256_cvtepi8_epi16(hi_128), 8);

                const __m256i lo02 = _mm256_shuffle_epi8(l_lo_02, n02);
                const __m256i lo13 = _mm256_shuffle_epi8(l_lo_13, n13);
                const __m256i lo46 = _mm256_shuffle_epi8(l_lo_46, n46);
                const __m256i lo57 = _mm256_shuffle_epi8(l_lo_57, n57);

                const __m256i u07 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_unpacklo_epi8(lo02, zero), _mm256_unpacklo_epi8(lo13, zero)),
                    _mm256_add_epi16(_mm256_unpacklo_epi8(lo46, zero), _mm256_unpacklo_epi8(lo57, zero)));
                const __m256i u8f = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_unpackhi_epi8(lo02, zero), _mm256_unpackhi_epi8(lo13, zero)),
                    _mm256_add_epi16(_mm256_unpackhi_epi8(lo46, zero), _mm256_unpackhi_epi8(lo57, zero)));

                const __m128i slo0 = _mm_add_epi16(_mm256_castsi256_si128(u07), _mm256_extracti128_si256(u07, 1));
                const __m128i slo1 = _mm_add_epi16(_mm256_castsi256_si128(u8f), _mm256_extracti128_si256(u8f, 1));

                const __m128i sum0_16 = _mm_add_epi16(_mm256_castsi256_si128(hi16), slo0);
                const __m128i sum1_16 = _mm_add_epi16(_mm256_extracti128_si256(hi16, 1), slo1);

                const __m256 sf0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(sum0_16));
                const __m256 sf1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(sum1_16));

                const __m256 dxv = _mm256_set1_ps(lv[t].dx[sb]);
                acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw0, dxv), sf0, acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw1, dxv), sf1, acc1[t]);
            }
        }
    }

    for (int t = 0; t < TC; ++t) {
        _mm256_storeu_ps(out_t[t] + r, acc0[t]);
        _mm256_storeu_ps(out_t[t] + r + 8, acc1[t]);
    }
}

}  // namespace

void q10_prepare_act_lut_avx2(const void* act_q8_0, int n, void* lut_dst) noexcept {
    const auto* src = static_cast<const uint8_t*>(act_q8_0);
    auto* base = static_cast<uint8_t*>(lut_dst);
    const int nsb = n / kQ80BlockElems;
    const size_t dx_bytes = ((static_cast<size_t>(nsb) * sizeof(float)) + 63u) & ~size_t{63u};
    auto* dx_out = reinterpret_cast<float*>(base + 64u);
    uint8_t* lut_out = base + 64u + dx_bytes;
    uint8_t* raw_out = lut_out + static_cast<size_t>(nsb) * 256u;

    std::memcpy(raw_out, src, static_cast<size_t>(nsb) * kQ80BlockBytes);

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* ablk = src + static_cast<size_t>(sb) * kQ80BlockBytes;
        dx_out[sb] = fp16_to_f32_avx2(rd_u16(ablk));
        const auto* qx = reinterpret_cast<const int8_t*>(ablk + 2);
        uint8_t* lt = lut_out + static_cast<size_t>(sb) * 256u;

        build_nib4_lut_avx2(qx + 0,  lt + 0,        reinterpret_cast<int8_t*>(lt + 32));
        build_nib4_lut_avx2(qx + 8,  lt + 0 + 16,   reinterpret_cast<int8_t*>(lt + 32 + 16));

        build_nib4_lut_avx2(qx + 4,  lt + 64,       reinterpret_cast<int8_t*>(lt + 96));
        build_nib4_lut_avx2(qx + 12, lt + 64 + 16,  reinterpret_cast<int8_t*>(lt + 96 + 16));

        build_nib4_lut_avx2(qx + 16, lt + 128,      reinterpret_cast<int8_t*>(lt + 160));
        build_nib4_lut_avx2(qx + 24, lt + 128 + 16, reinterpret_cast<int8_t*>(lt + 160 + 16));

        build_nib4_lut_avx2(qx + 20, lt + 192,      reinterpret_cast<int8_t*>(lt + 224));
        build_nib4_lut_avx2(qx + 28, lt + 192 + 16, reinterpret_cast<int8_t*>(lt + 224 + 16));
    }
}

float q10_dot_q8_0_avx2(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
    const int nb = n / kQ10BlockElems;
    const __m256i sh = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bitmask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wblk = w_row + static_cast<size_t>(b) * kQ10BlockBytes;
        const float dw = fp16_to_f32_avx2(rd_u16(wblk));
        const uint8_t* qs = wblk + 2;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* ablk = act_q8_0 + static_cast<size_t>(b * 4 + g) * kQ80BlockBytes;
            const float dx = fp16_to_f32_avx2(rd_u16(ablk));
            const uint32_t m32 = rd_u32(qs + g * 4);
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ablk + 2));
            const __m256i uv = _mm256_xor_si256(qv, bias);
            const __m256i bmask = _mm256_cmpeq_epi8(
                _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m32)), sh), bitmask),
                bitmask);
            const int32_t sum_pos_u = hsum_epi64_sad(_mm256_sad_epu8(_mm256_and_si256(uv, bmask), zero));
            const int32_t sum_all_u = hsum_epi64_sad(_mm256_sad_epu8(uv, zero));
            const int32_t sum = 2 * sum_pos_u - sum_all_u + 4096 - 256 * popcnt32(m32);
            acc += (dw * dx) * static_cast<float>(sum);
        }
    }
    return acc;
}

void q10_rows_lut_avx2_impl(const uint8_t* w, size_t rb, int n,
                            const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept {
    const int nb = n / kQ10BlockElems;
    constexpr int kTile = 4;
    for (int t0 = 0; t0 < nt; t0 += kTile) {
        const int tc = (nt - t0 < kTile) ? (nt - t0) : kTile;
        LutView lv[kTile];
        float* ot[kTile];
        for (int t = 0; t < tc; ++t) {
            lv[t] = view_lut(luts[t0 + t], n);
            ot[t] = out[t0 + t];
        }
        int r = r0;
        for (; r + 16 <= r1; r += 16) {
            const uint8_t* w_base = w + static_cast<size_t>(r) * rb;
            switch (tc) {
                case 1: q10_rows16_lut_tc<1>(w_base, rb, nb, lv, ot, r); break;
                case 2: q10_rows16_lut_tc<2>(w_base, rb, nb, lv, ot, r); break;
                case 3: q10_rows16_lut_tc<3>(w_base, rb, nb, lv, ot, r); break;
                default: q10_rows16_lut_tc<4>(w_base, rb, nb, lv, ot, r); break;
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* w_row = w + static_cast<size_t>(r) * rb;
            for (int t = 0; t < tc; ++t) {
                ot[t][r] = q10_dot_q8_0_avx2(w_row, lv[t].raw, n);
            }
        }
    }
}

void q10_rows_avx2_impl(const uint8_t* w, size_t rb, int n,
                        const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    if (r1 - r0 < 16) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* w_row = w + static_cast<size_t>(r) * rb;
            for (int t = 0; t < nt; ++t) {
                out[t][r] = q10_dot_q8_0_avx2(w_row, static_cast<const uint8_t*>(acts_q8_0[t]), n);
            }
        }
        return;
    }
    constexpr int kTile = 4;
    const size_t lbytes = q10_act_lut_bytes(n);
    static thread_local std::vector<uint8_t> tl_buf;
    const size_t need = static_cast<size_t>(kTile) * lbytes + 64u;
    if (tl_buf.size() < need) tl_buf.resize(need);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(tl_buf.data());
    uint8_t* aligned = reinterpret_cast<uint8_t*>((raw_addr + 63u) & ~uintptr_t{63u});

    for (int t0 = 0; t0 < nt; t0 += kTile) {
        const int tc = (nt - t0 < kTile) ? (nt - t0) : kTile;
        const void* lptrs[kTile];
        for (int t = 0; t < tc; ++t) {
            uint8_t* dst = aligned + static_cast<size_t>(t) * lbytes;
            q10_prepare_act_lut_avx2(acts_q8_0[t0 + t], n, dst);
            lptrs[t] = dst;
        }
        q10_rows_lut_avx2_impl(w, rb, n, lptrs, tc, out + t0, r0, r1);
    }
}

#else

void q10_prepare_act_lut_avx2(const void* act_q8_0, int n, void* lut_dst) noexcept {
    std::memcpy(lut_dst, act_q8_0, static_cast<size_t>(n / kQ80BlockElems) * kQ80BlockBytes);
}

float q10_dot_q8_0_avx2(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
    return q10_dot_q8_0_scalar(w_row, act_q8_0, n);
}

void q10_rows_lut_avx2_impl(const uint8_t* w, size_t rb, int n,
                            const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept {
    q10_rows_tier(Q10CpuTier::Scalar, w, rb, n, luts, nt, out, r0, r1);
}

void q10_rows_avx2_impl(const uint8_t* w, size_t rb, int n,
                        const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    q10_rows_tier(Q10CpuTier::Scalar, w, rb, n, acts_q8_0, nt, out, r0, r1);
}

#endif

}  // namespace strata::ds4::gguf
