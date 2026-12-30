// Strata cleanroom Q1_0 (GGUF type 41) AVX-512 CPU kernel (compiled with AVX-512 F/BW/VL/DQ in its own TU).
// Uses a 16-row split-byte 4-bit 512-bit vpshufb LUT (4 nibbles/op, 2 vpshufb per 32-element sub-block)
// with exact int16 sub-block sums and exact scalar FP32 order: 100% bit-identical to q10_dot_q8_0_scalar.
#include "ds4_q10_cpu.hpp"

#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DS4_Q10_HAS_AVX512_TU 1
#endif

namespace strata::ds4::gguf {

#if defined(DS4_Q10_HAS_AVX512_TU)
namespace {

inline float fp16_to_f32_avx512(uint16_t h) noexcept {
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

inline void build_nib4_lut(const int8_t* q, uint8_t* lo_out, int8_t* hi_out) noexcept {
    const int32_t q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    const int32_t a[4] = {-q0 - q1, q0 - q1, -q0 + q1, q0 + q1};
    const int32_t b[4] = {-q2 - q3, q2 - q3, -q2 + q3, q2 + q3};
    for (int hi_i = 0; hi_i < 4; ++hi_i) {
        const int32_t bv = b[hi_i];
        for (int lo_i = 0; lo_i < 4; ++lo_i) {
            const int32_t s = a[lo_i] + bv;
            const int idx = (hi_i << 2) | lo_i;
            lo_out[idx] = static_cast<uint8_t>(s & 0xFF);
            hi_out[idx] = static_cast<int8_t>(s >> 8);
        }
    }
}

// AVX-512 LUT layout per sub-block (256 bytes, 64-byte aligned):
//   [0..64):    lut_lo_even = [nib0(16B) | nib2(16B) | nib4(16B) | nib6(16B)]
//   [64..128):  lut_hi_even = [nib0(16B) | nib2(16B) | nib4(16B) | nib6(16B)]
//   [128..192): lut_lo_odd  = [nib1(16B) | nib3(16B) | nib5(16B) | nib7(16B)]
//   [192..256): lut_hi_odd  = [nib1(16B) | nib3(16B) | nib5(16B) | nib7(16B)]
struct LutView512 {
    const float* dx;
    const uint8_t* lut;
    const uint8_t* raw;
};

inline LutView512 view_lut512(const void* buf, int n) noexcept {
    const auto* base = static_cast<const uint8_t*>(buf);
    const size_t nsb = static_cast<size_t>(n / kQ80BlockElems);
    const size_t dx_bytes = ((nsb * sizeof(float)) + 63u) & ~size_t{63u};
    LutView512 v;
    v.dx = reinterpret_cast<const float*>(base + 64u);
    v.lut = base + 64u + dx_bytes;
    v.raw = v.lut + nsb * 256u;
    return v;
}

inline int32_t dot32_mask_avx512(const uint8_t* qx, uint32_t m32, __m512i zero, __m512i ones) noexcept {
    const __m512i q16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx)));
    const __m512i sq16 = _mm512_mask_sub_epi16(q16, static_cast<__mmask32>(~m32), zero, q16);
    const __m512i p32 = _mm512_madd_epi16(sq16, ones);
    return _mm512_reduce_add_epi32(p32);
}

template <int TC>
inline void q10_rows16_lut512_tc(const uint8_t* w_base, size_t rb, int nb,
                                 const LutView512* lv, float* const* out_t, int r) noexcept {
    const __m256i sh_tr = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();

    const uint8_t* w0 = w_base;
    const uint8_t* w4 = w_base + 4u * rb;
    const uint8_t* w8 = w_base + 8u * rb;
    const uint8_t* w12 = w_base + 12u * rb;
    const size_t rb2 = rb + rb;
    const size_t rb3 = rb2 + rb;

    __m512 acc[TC];
    for (int t = 0; t < TC; ++t) acc[t] = _mm512_setzero_ps();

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

        const __m256i dwh = _mm256_setr_epi16(
            static_cast<short>(rd_u16(p0)),
            static_cast<short>(rd_u16(p0 + rb)),
            static_cast<short>(rd_u16(p0 + rb2)),
            static_cast<short>(rd_u16(p0 + rb3)),
            static_cast<short>(rd_u16(p4)),
            static_cast<short>(rd_u16(p4 + rb)),
            static_cast<short>(rd_u16(p4 + rb2)),
            static_cast<short>(rd_u16(p4 + rb3)),
            static_cast<short>(rd_u16(p8)),
            static_cast<short>(rd_u16(p8 + rb)),
            static_cast<short>(rd_u16(p8 + rb2)),
            static_cast<short>(rd_u16(p8 + rb3)),
            static_cast<short>(rd_u16(p12)),
            static_cast<short>(rd_u16(p12 + rb)),
            static_cast<short>(rd_u16(p12 + rb2)),
            static_cast<short>(rd_u16(p12 + rb3)));
        const __m512 dw = _mm512_cvtph_ps(dwh);

        for (int g = 0; g < 4; ++g) {
            const size_t qoff = 2u + static_cast<size_t>(g) * 4u;
            const __m128i r0_3 = _mm_setr_epi32(
                static_cast<int>(rd_u32(p0 + qoff)),
                static_cast<int>(rd_u32(p0 + rb + qoff)),
                static_cast<int>(rd_u32(p0 + rb2 + qoff)),
                static_cast<int>(rd_u32(p0 + rb3 + qoff)));
            const __m128i r4_7 = _mm_setr_epi32(
                static_cast<int>(rd_u32(p4 + qoff)),
                static_cast<int>(rd_u32(p4 + rb + qoff)),
                static_cast<int>(rd_u32(p4 + rb2 + qoff)),
                static_cast<int>(rd_u32(p4 + rb3 + qoff)));
            const __m128i r8_11 = _mm_setr_epi32(
                static_cast<int>(rd_u32(p8 + qoff)),
                static_cast<int>(rd_u32(p8 + rb + qoff)),
                static_cast<int>(rd_u32(p8 + rb2 + qoff)),
                static_cast<int>(rd_u32(p8 + rb3 + qoff)));
            const __m128i r12_15 = _mm_setr_epi32(
                static_cast<int>(rd_u32(p12 + qoff)),
                static_cast<int>(rd_u32(p12 + rb + qoff)),
                static_cast<int>(rd_u32(p12 + rb2 + qoff)),
                static_cast<int>(rd_u32(p12 + rb3 + qoff)));

            const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0_3), r8_11, 1);
            const __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(r4_7), r12_15, 1);
            const __m256i t0 = _mm256_shuffle_epi8(v0, sh_tr);
            const __m256i t1 = _mm256_shuffle_epi8(v1, sh_tr);
            const __m256i B01 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(t0, t1), _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i B23 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(t0, t1), _MM_SHUFFLE(3, 1, 2, 0));
            const __m512i B0123 = _mm512_inserti64x4(_mm512_castsi256_si512(B01), B23, 1);

            const __m512i n_ev = _mm512_and_si512(B0123, mask0f);
            const __m512i n_od = _mm512_and_si512(_mm512_srli_epi16(B0123, 4), mask0f);

            const int sb = b * 4 + g;
            const size_t loff = static_cast<size_t>(sb) * 256u;

            for (int t = 0; t < TC; ++t) {
                const uint8_t* lt = lv[t].lut + loff;
                const __m512i lo_ev = _mm512_shuffle_epi8(_mm512_loadu_si512(lt + 0), n_ev);
                const __m512i hi_ev = _mm512_shuffle_epi8(_mm512_loadu_si512(lt + 64), n_ev);
                const __m512i lo_od = _mm512_shuffle_epi8(_mm512_loadu_si512(lt + 128), n_od);
                const __m512i hi_od = _mm512_shuffle_epi8(_mm512_loadu_si512(lt + 192), n_od);

                // High bytes: sum 4 lanes of 16 signed bytes -> exact [-16, +16].
                const __m512i hi_s = _mm512_add_epi8(hi_ev, hi_od);
                const __m256i hi_256 = _mm256_add_epi8(_mm512_castsi512_si256(hi_s), _mm512_extracti64x4_epi64(hi_s, 1));
                const __m128i hi_128 = _mm_add_epi8(_mm256_castsi256_si128(hi_256), _mm256_extracti128_si256(hi_256, 1));
                const __m256i hi16 = _mm256_slli_epi16(_mm256_cvtepi8_epi16(hi_128), 8);

                // Low unsigned bytes: unpack to uint16 across 4 lanes, reduce to 16 int16s.
                const __m512i u07 = _mm512_add_epi16(_mm512_unpacklo_epi8(lo_ev, zero), _mm512_unpacklo_epi8(lo_od, zero));
                const __m512i u8f = _mm512_add_epi16(_mm512_unpackhi_epi8(lo_ev, zero), _mm512_unpackhi_epi8(lo_od, zero));
                const __m256i u07_2 = _mm256_add_epi16(_mm512_castsi512_si256(u07), _mm512_extracti64x4_epi64(u07, 1));
                const __m256i u8f_2 = _mm256_add_epi16(_mm512_castsi512_si256(u8f), _mm512_extracti64x4_epi64(u8f, 1));
                const __m128i slo0 = _mm_add_epi16(_mm256_castsi256_si128(u07_2), _mm256_extracti128_si256(u07_2, 1));
                const __m128i slo1 = _mm_add_epi16(_mm256_castsi256_si128(u8f_2), _mm256_extracti128_si256(u8f_2, 1));
                const __m256i slo = _mm256_inserti128_si256(_mm256_castsi128_si256(slo0), slo1, 1);

                const __m256i sum16 = _mm256_add_epi16(hi16, slo);
                const __m512 sf = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(sum16));
                const __m512 dxv = _mm512_set1_ps(lv[t].dx[sb]);
                acc[t] = _mm512_add_ps(acc[t], _mm512_mul_ps(_mm512_mul_ps(dw, dxv), sf));
            }
        }
    }

    for (int t = 0; t < TC; ++t) {
        _mm512_storeu_ps(out_t[t] + r, acc[t]);
    }
}

}  // namespace

void q10_prepare_act_lut_avx512(const void* act_q8_0, int n, void* lut_dst) noexcept {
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
        dx_out[sb] = fp16_to_f32_avx512(rd_u16(ablk));
        const auto* qx = reinterpret_cast<const int8_t*>(ablk + 2);
        uint8_t* lt = lut_out + static_cast<size_t>(sb) * 256u;

        // Even nibbles 0,2,4,6 -> lo at [0..64), hi at [64..128)
        build_nib4_lut(qx + 0,  lt + 0,   reinterpret_cast<int8_t*>(lt + 64));
        build_nib4_lut(qx + 8,  lt + 16,  reinterpret_cast<int8_t*>(lt + 80));
        build_nib4_lut(qx + 16, lt + 32,  reinterpret_cast<int8_t*>(lt + 96));
        build_nib4_lut(qx + 24, lt + 48,  reinterpret_cast<int8_t*>(lt + 112));

        // Odd nibbles 1,3,5,7 -> lo at [128..192), hi at [192..256)
        build_nib4_lut(qx + 4,  lt + 128, reinterpret_cast<int8_t*>(lt + 192));
        build_nib4_lut(qx + 12, lt + 144, reinterpret_cast<int8_t*>(lt + 208));
        build_nib4_lut(qx + 20, lt + 160, reinterpret_cast<int8_t*>(lt + 224));
        build_nib4_lut(qx + 28, lt + 176, reinterpret_cast<int8_t*>(lt + 240));
    }
}

float q10_dot_q8_0_avx512(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
    const int nb = n / kQ10BlockElems;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi16(1);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wblk = w_row + static_cast<size_t>(b) * kQ10BlockBytes;
        const float dw = fp16_to_f32_avx512(rd_u16(wblk));
        const uint8_t* qs = wblk + 2;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* ablk = act_q8_0 + static_cast<size_t>(b * 4 + g) * kQ80BlockBytes;
            const float dx = fp16_to_f32_avx512(rd_u16(ablk));
            const int32_t sum = dot32_mask_avx512(ablk + 2, rd_u32(qs + g * 4), zero, ones);
            acc += (dw * dx) * static_cast<float>(sum);
        }
    }
    return acc;
}

void q10_rows_lut_avx512_impl(const uint8_t* w, size_t rb, int n,
                              const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept {
    const int nb = n / kQ10BlockElems;
    constexpr int kTile = 4;
    for (int t0 = 0; t0 < nt; t0 += kTile) {
        const int tc = (nt - t0 < kTile) ? (nt - t0) : kTile;
        LutView512 lv[kTile];
        float* ot[kTile];
        for (int t = 0; t < tc; ++t) {
            lv[t] = view_lut512(luts[t0 + t], n);
            ot[t] = out[t0 + t];
        }
        int r = r0;
        for (; r + 16 <= r1; r += 16) {
            const uint8_t* w_base = w + static_cast<size_t>(r) * rb;
            switch (tc) {
                case 1: q10_rows16_lut512_tc<1>(w_base, rb, nb, lv, ot, r); break;
                case 2: q10_rows16_lut512_tc<2>(w_base, rb, nb, lv, ot, r); break;
                case 3: q10_rows16_lut512_tc<3>(w_base, rb, nb, lv, ot, r); break;
                default: q10_rows16_lut512_tc<4>(w_base, rb, nb, lv, ot, r); break;
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* w_row = w + static_cast<size_t>(r) * rb;
            for (int t = 0; t < tc; ++t) {
                ot[t][r] = q10_dot_q8_0_avx512(w_row, lv[t].raw, n);
            }
        }
    }
}

void q10_rows_avx512_impl(const uint8_t* w, size_t rb, int n,
                          const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    if (r1 - r0 < 16) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* w_row = w + static_cast<size_t>(r) * rb;
            for (int t = 0; t < nt; ++t) {
                out[t][r] = q10_dot_q8_0_avx512(w_row, static_cast<const uint8_t*>(acts_q8_0[t]), n);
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
            q10_prepare_act_lut_avx512(acts_q8_0[t0 + t], n, dst);
            lptrs[t] = dst;
        }
        q10_rows_lut_avx512_impl(w, rb, n, lptrs, tc, out + t0, r0, r1);
    }
}

#else

void q10_prepare_act_lut_avx512(const void* act_q8_0, int n, void* lut_dst) noexcept {
    std::memcpy(lut_dst, act_q8_0, static_cast<size_t>(n / kQ80BlockElems) * kQ80BlockBytes);
}

float q10_dot_q8_0_avx512(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
    return q10_dot_q8_0_scalar(w_row, act_q8_0, n);
}

void q10_rows_lut_avx512_impl(const uint8_t* w, size_t rb, int n,
                              const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept {
    q10_rows_tier(Q10CpuTier::Scalar, w, rb, n, luts, nt, out, r0, r1);
}

void q10_rows_avx512_impl(const uint8_t* w, size_t rb, int n,
                          const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    q10_rows_tier(Q10CpuTier::Scalar, w, rb, n, acts_q8_0, nt, out, r0, r1);
}

#endif

}  // namespace strata::ds4::gguf
