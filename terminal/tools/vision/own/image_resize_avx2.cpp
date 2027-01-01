// tools/vision/own/image_resize_avx2.cpp - AVX2 bit-exact separable bicubic resampler (22-bit fixed point).
// Ported from Basalt commit 5b13a46 (preprocess_avx2.cpp); byte-for-byte identical to scalar pass_x / pass_y.
#include "image_resize_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#include <immintrin.h>

namespace strata_vit::detail {

namespace {

inline uint8_t clip8_scalar(int32_t v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline __m256i combine128(__m128i lo, __m128i hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

void transpose_8rows_rgb(const uint8_t* const rows[8], int iw, int in_lo, int in_hi, uint8_t* buf) {
    int c = in_lo;
    const int c_simd_end = (std::min)(in_hi - 3, iw - 5);
    for (; c < c_simd_end; c += 4) {
        const size_t off = static_cast<size_t>(c) * 3;
        const __m256i m04 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[0] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4] + off)));
        const __m256i m15 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[1] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[5] + off)));
        const __m256i m26 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[2] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[6] + off)));
        const __m256i m37 = combine128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[3] + off)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[7] + off)));

        const __m256i a0 = _mm256_unpacklo_epi8(m04, m15);
        const __m256i a1 = _mm256_unpackhi_epi8(m04, m15);
        const __m256i a2 = _mm256_unpacklo_epi8(m26, m37);
        const __m256i a3 = _mm256_unpackhi_epi8(m26, m37);

        const __m256i b0 = _mm256_unpacklo_epi16(a0, a2);
        const __m256i b1 = _mm256_unpackhi_epi16(a0, a2);
        const __m256i b2 = _mm256_unpacklo_epi16(a1, a3);

        uint8_t* out = buf + static_cast<size_t>(c - in_lo) * 24;
        const __m128i b0_lo = _mm256_castsi256_si128(b0);
        const __m128i b0_hi = _mm256_extracti128_si256(b0, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 0), _mm_unpacklo_epi32(b0_lo, b0_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16), _mm_unpackhi_epi32(b0_lo, b0_hi));

        const __m128i b1_lo = _mm256_castsi256_si128(b1);
        const __m128i b1_hi = _mm256_extracti128_si256(b1, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 32), _mm_unpacklo_epi32(b1_lo, b1_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 48), _mm_unpackhi_epi32(b1_lo, b1_hi));

        const __m128i b2_lo = _mm256_castsi256_si128(b2);
        const __m128i b2_hi = _mm256_extracti128_si256(b2, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 64), _mm_unpacklo_epi32(b2_lo, b2_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 80), _mm_unpackhi_epi32(b2_lo, b2_hi));
    }

    for (; c < in_hi; ++c) {
        uint8_t* out = buf + static_cast<size_t>(c - in_lo) * 24;
        const size_t off = static_cast<size_t>(c) * 3;
        for (int r = 0; r < 8; ++r) {
            const uint8_t* p = rows[r] + off;
            out[r] = p[0];
            out[8 + r] = p[1];
            out[16 + r] = p[2];
        }
    }
}

void untranspose_8rows_rgb(const uint8_t* obuf, uint8_t* const drows[8], int rem, int x0, int x1, int ow) {
    int x = x0;
    const int x_simd_end = (rem == 8) ? (std::min)(x1 - 3, ow - 5) : x0;
    const __m128i zero128 = _mm_setzero_si128();
    for (; x < x_simd_end; x += 4) {
        const uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
        const __m128i b01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 0));
        const __m128i b23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 16));
        const __m128i b45 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 32));
        const __m128i b67 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 48));
        const __m128i b89 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 64));
        const __m128i bab = _mm_loadu_si128(reinterpret_cast<const __m128i*>(o + 80));

        const __m128i p0 = _mm_unpacklo_epi8(b01, _mm_srli_si128(b01, 8));
        const __m128i p1 = _mm_unpacklo_epi8(b23, _mm_srli_si128(b23, 8));
        const __m128i p2 = _mm_unpacklo_epi8(b45, _mm_srli_si128(b45, 8));
        const __m128i p3 = _mm_unpacklo_epi8(b67, _mm_srli_si128(b67, 8));
        const __m128i p4 = _mm_unpacklo_epi8(b89, _mm_srli_si128(b89, 8));
        const __m128i p5 = _mm_unpacklo_epi8(bab, _mm_srli_si128(bab, 8));

        const __m128i q0_lo = _mm_unpacklo_epi16(p0, p1);
        const __m128i q0_hi = _mm_unpackhi_epi16(p0, p1);
        const __m128i q1_lo = _mm_unpacklo_epi16(p2, p3);
        const __m128i q1_hi = _mm_unpackhi_epi16(p2, p3);
        const __m128i q2_lo = _mm_unpacklo_epi16(p4, p5);
        const __m128i q2_hi = _mm_unpackhi_epi16(p4, p5);

        const __m128i r01_0 = _mm_unpacklo_epi32(q0_lo, q1_lo);
        const __m128i r23_0 = _mm_unpackhi_epi32(q0_lo, q1_lo);
        const __m128i r45_0 = _mm_unpacklo_epi32(q0_hi, q1_hi);
        const __m128i r67_0 = _mm_unpackhi_epi32(q0_hi, q1_hi);

        const __m128i r01_1 = _mm_unpacklo_epi32(q2_lo, zero128);
        const __m128i r23_1 = _mm_unpackhi_epi32(q2_lo, zero128);
        const __m128i r45_1 = _mm_unpacklo_epi32(q2_hi, zero128);
        const __m128i r67_1 = _mm_unpackhi_epi32(q2_hi, zero128);

        const size_t x3 = static_cast<size_t>(x) * 3;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[0] + x3), _mm_unpacklo_epi64(r01_0, r01_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[1] + x3), _mm_unpackhi_epi64(r01_0, r01_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[2] + x3), _mm_unpacklo_epi64(r23_0, r23_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[3] + x3), _mm_unpackhi_epi64(r23_0, r23_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[4] + x3), _mm_unpacklo_epi64(r45_0, r45_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[5] + x3), _mm_unpackhi_epi64(r45_0, r45_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[6] + x3), _mm_unpacklo_epi64(r67_0, r67_1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(drows[7] + x3), _mm_unpackhi_epi64(r67_0, r67_1));
    }

    for (; x < x1; ++x) {
        const uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
        const size_t x3 = static_cast<size_t>(x) * 3;
        for (int r = 0; r < rem; ++r) {
            drows[r][x3] = o[r];
            drows[r][x3 + 1] = o[8 + r];
            drows[r][x3 + 2] = o[16 + r];
        }
    }
}

inline void pack32_store(uint8_t* out, __m256i a0, __m256i a1, __m256i a2, __m256i a3, __m256i vperm) {
    const __m256i s0 = _mm256_srai_epi32(a0, kPrecisionBits);
    const __m256i s1 = _mm256_srai_epi32(a1, kPrecisionBits);
    const __m256i s2 = _mm256_srai_epi32(a2, kPrecisionBits);
    const __m256i s3 = _mm256_srai_epi32(a3, kPrecisionBits);
    const __m256i p01 = _mm256_packs_epi32(s0, s1);
    const __m256i p23 = _mm256_packs_epi32(s2, s3);
    const __m256i u = _mm256_packus_epi16(p01, p23);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permutevar8x32_epi32(u, vperm));
}

inline void resample_y_row(const uint8_t* base0, int n0, const int32_t* k, uint8_t* dst_row, size_t row,
                           __m256i vround, __m256i vperm) {
    size_t j = 0;
    for (; j + 64 <= row; j += 64) {
        __m256i a0 = vround, a1 = vround, a2 = vround, a3 = vround;
        __m256i a4 = vround, a5 = vround, a6 = vround, a7 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
            a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16))), vk));
            a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 24))), vk));
            a4 = _mm256_add_epi32(a4, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 32))), vk));
            a5 = _mm256_add_epi32(a5, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 40))), vk));
            a6 = _mm256_add_epi32(a6, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 48))), vk));
            a7 = _mm256_add_epi32(a7, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 56))), vk));
        }
        pack32_store(dst_row + j, a0, a1, a2, a3, vperm);
        pack32_store(dst_row + j + 32, a4, a5, a6, a7, vperm);
    }

    if (j + 32 <= row) {
        __m256i a0 = vround, a1 = vround, a2 = vround, a3 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
            a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 16))), vk));
            a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 24))), vk));
        }
        pack32_store(dst_row + j, a0, a1, a2, a3, vperm);
        j += 32;
    }

    if (j + 16 <= row) {
        __m256i a0 = vround, a1 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 0))), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 8))), vk));
        }
        const __m256i s0 = _mm256_srai_epi32(a0, kPrecisionBits);
        const __m256i s1 = _mm256_srai_epi32(a1, kPrecisionBits);
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(s0, s1), 0xD8);
        const __m128i u16 = _mm_packus_epi16(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + j), u16);
        j += 16;
    }

    if (j + 8 <= row) {
        __m256i a0 = vround;
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) {
            const __m256i vk = _mm256_set1_epi32(k[i]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s))), vk));
        }
        const __m256i s0 = _mm256_srai_epi32(a0, kPrecisionBits);
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
        const __m128i u8 = _mm_packus_epi16(p0, p0);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_row + j), u8);
        j += 8;
    }

    for (; j < row; ++j) {
        int32_t acc = 1 << (kPrecisionBits - 1);
        const uint8_t* s = base0 + j;
        for (int i = 0; i < n0; ++i, s += row) acc += static_cast<int32_t>(*s) * k[i];
        dst_row[j] = clip8_scalar(acc >> kPrecisionBits);
    }
}

}  // namespace

void pass_x_avx2(const uint8_t* src, int w, int h, uint8_t* dst, int out_w, const ResizeTaps& t) {
    if (w <= 0 || h <= 0 || out_w <= 0) return;

    const size_t src_stride = static_cast<size_t>(w) * 3;
    const size_t dst_stride = static_cast<size_t>(out_w) * 3;
    const int* starts = t.first.data();
    const int* counts = t.count.data();
    const int32_t* weights = t.w.data();
    const size_t ksize = static_cast<size_t>(t.stride);

    constexpr int kInTile = 512;
    constexpr int kOutTile = 256;
    alignas(32) uint8_t stack_buf[kInTile * 24];
    alignas(32) uint8_t obuf[kOutTile * 24];
    std::vector<uint8_t> heap_buf;

    const __m256i vround = _mm256_set1_epi32(1 << (kPrecisionBits - 1));

    for (int y = 0; y < h; y += 8) {
        const int rem = (std::min)(8, h - y);
        const uint8_t* rows[8];
        uint8_t* drows[8];
        rows[0] = src + static_cast<size_t>(y) * src_stride;
        drows[0] = dst + static_cast<size_t>(y) * dst_stride;
        for (int r = 1; r < 8; ++r) {
            rows[r] = (r < rem) ? rows[r - 1] + src_stride : rows[r - 1];
            drows[r] = (r < rem) ? drows[r - 1] + dst_stride : drows[r - 1];
        }

        int x0 = 0;
        while (x0 < out_w) {
            const int in_lo = starts[x0];
            int in_hi = starts[x0] + counts[x0];
            int x1 = x0 + 1;
            while (x1 < out_w && (x1 - x0) < kOutTile) {
                const int s = starts[x1];
                const int e = s + counts[x1];
                if (s < in_lo || (std::max)(in_hi, e) - in_lo > kInTile) break;
                if (e > in_hi) in_hi = e;
                ++x1;
            }

            const int span = in_hi - in_lo;
            uint8_t* buf = stack_buf;
            if (span > kInTile) {
                heap_buf.resize(static_cast<size_t>(span) * 24);
                buf = heap_buf.data();
            }
            if (span > 0) transpose_8rows_rgb(rows, w, in_lo, in_hi, buf);

            for (int x = x0; x < x1; ++x) {
                const int cnt = counts[x];
                const int32_t* k = weights + static_cast<size_t>(x) * ksize;
                const uint8_t* col = buf + static_cast<size_t>(starts[x] - in_lo) * 24;

                __m256i accR = vround;
                __m256i accG = vround;
                __m256i accB = vround;

                int i = 0;
                for (; i + 2 <= cnt; i += 2, col += 48) {
                    const __m256i vk0 = _mm256_set1_epi32(k[i]);
                    accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 0))), vk0));
                    accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 8))), vk0));
                    accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 16))), vk0));

                    const __m256i vk1 = _mm256_set1_epi32(k[i + 1]);
                    accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 24))), vk1));
                    accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 32))), vk1));
                    accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 40))), vk1));
                }
                if (i < cnt) {
                    const __m256i vk0 = _mm256_set1_epi32(k[i]);
                    accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 0))), vk0));
                    accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 8))), vk0));
                    accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(col + 16))), vk0));
                }

                const __m256i sR = _mm256_srai_epi32(accR, kPrecisionBits);
                const __m256i sG = _mm256_srai_epi32(accG, kPrecisionBits);
                const __m256i sB = _mm256_srai_epi32(accB, kPrecisionBits);
                const __m128i r16 = _mm_packs_epi32(_mm256_castsi256_si128(sR), _mm256_extracti128_si256(sR, 1));
                const __m128i g16 = _mm_packs_epi32(_mm256_castsi256_si128(sG), _mm256_extracti128_si256(sG, 1));
                const __m128i b16 = _mm_packs_epi32(_mm256_castsi256_si128(sB), _mm256_extracti128_si256(sB, 1));

                uint8_t* o = obuf + static_cast<size_t>(x - x0) * 24;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(o + 0), _mm_packus_epi16(r16, g16));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(o + 16), _mm_packus_epi16(b16, b16));
            }

            untranspose_8rows_rgb(obuf, drows, rem, x0, x1, out_w);
            x0 = x1;
        }
    }
}

void pass_y_avx2(const uint8_t* src, int w, int out_h, uint8_t* dst, const ResizeTaps& t) {
    if (w <= 0 || out_h <= 0) return;

    const size_t row = static_cast<size_t>(w) * 3;
    const __m256i vround = _mm256_set1_epi32(1 << (kPrecisionBits - 1));
    const __m256i vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const int* starts = t.first.data();
    const int* counts = t.count.data();
    const int32_t* weights = t.w.data();
    const size_t ksize = static_cast<size_t>(t.stride);

    for (int y = 0; y < out_h; ++y) {
        resample_y_row(src + static_cast<size_t>(starts[y]) * row, counts[y],
                       weights + static_cast<size_t>(y) * ksize,
                       dst + static_cast<size_t>(y) * row,
                       row, vround, vperm);
    }
}

}  // namespace strata_vit::detail
#endif
