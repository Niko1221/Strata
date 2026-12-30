#pragma once
// cpu_rows.hpp — rows of quantised weight matrices times Q8_1 activations on x86 CPUs. C++17 and intrinsics, no compiler flags needed: every
// function names its instruction set itself, and best_isa() asks the processor.
//
//   cpu::Codebook book;  cpu::register_codebook(cpu::Fmt::kIQ2XXS, magnitudes, unit, &book);       // once; Q4_K needs none
//   cpu::rows(isa, fmt, w, rows, K, x, M, book, y);          // y[m][n] = sum over k of W[n][k] * x_m[k], n = 0 .. rows - 1
//
// The weight formats are the GGUF block layouts described in wave2_formats.cuh. rows has to be even, K a multiple of 256.
// Codebooks are runtime inputs: one byte per weight, 8 (IQ2) or 4 (IQ3) weights per code, every byte 1..63, at most 4 (IQ2) or 8 (IQ3)
// different values. register_codebook() checks this. IQ1_S and IQ1_M (layouts: FORMATS.md of Task 25b) share one codebook of 2048 codes with 8 values of
// -1, 0, +1 and a constant shift: register_ternary(). They run on the AVX2 path everywhere.
//
// Paths:
//   kAvx2     AVX2, FMA, F16C. Codes are looked up with plain loads (no gather: it is slow on many processors).
//   kVbmi512  AVX-512 F/BW/DQ/VL/VNNI/VBMI and GFNI: Ice Lake, Sapphire and Emerald Rapids, Zen 4, Zen 5. The whole codebook sits in registers or in
//             2 KB of L1; one byte permutation looks up 64 codes at once. Processors with AVX-512 but without VBMI take the AVX2 path.

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define STRATA_CPU_AVX2
#define STRATA_CPU_VBMI
#define STRATA_CPU_INLINE __forceinline
#else
#define STRATA_CPU_AVX2 __attribute__((target("avx2,fma,f16c,bmi,bmi2")))
#define STRATA_CPU_VBMI __attribute__((target("avx2,fma,f16c,bmi,bmi2,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,gfni")))
#define STRATA_CPU_INLINE inline __attribute__((always_inline))
#endif

namespace strata::cpu {

enum class Fmt : int { kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS, kIQ3S, kQ4K, kIQ1S, kIQ1M };
constexpr int kFormats = 8;
enum class Isa : int { kNone, kAvx2, kVbmi512 };

constexpr int kMaxRowsX = 8;  // activation rows (tokens) per call

inline std::size_t block_bytes(Fmt f) {
    switch (f) {
        case Fmt::kIQ2XXS: return 66;
        case Fmt::kIQ2XS: return 74;
        case Fmt::kIQ2S: return 82;
        case Fmt::kIQ3XXS: return 98;
        case Fmt::kIQ3S: return 110;
        case Fmt::kIQ1S: return 50;
        case Fmt::kIQ1M: return 56;
        default: return 144;
    }
}
inline std::size_t row_bytes(Fmt f, int K) { return static_cast<std::size_t>(K / 256) * block_bytes(f); }

inline Isa best_isa() {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
    int a[4], b[4], c[4];
    __cpuid(a, 1);
    __cpuidex(b, 7, 0);
    const bool os = (a[2] >> 27 & 1) != 0;
    const unsigned long long xcr = os ? _xgetbv(0) : 0;
    const bool avx2 = os && (xcr & 6) == 6 && (b[1] >> 5 & 1) && (a[2] >> 12 & 1) && (a[2] >> 29 & 1);
    const bool vbmi = avx2 && (xcr & 0xE6) == 0xE6 && (b[1] >> 16 & 1) && (b[1] >> 17 & 1) && (b[1] >> 30 & 1) && (b[1] >> 31 & 1) && (b[2] >> 1 & 1) && (b[2] >> 11 & 1) && (b[2] >> 8 & 1);
    (void)c;
    return vbmi ? Isa::kVbmi512 : avx2 ? Isa::kAvx2 : Isa::kNone;
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi2");
    const bool vbmi = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
                      __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("gfni");
    return vbmi ? Isa::kVbmi512 : avx2 ? Isa::kAvx2 : Isa::kNone;
#else
    return Isa::kNone;
#endif
}
inline const char* isa_name(Isa i) { return i == Isa::kVbmi512 ? "avx512-vbmi-vnni" : i == Isa::kAvx2 ? "avx2" : "none"; }

struct alignas(64) Codebook {
    std::uint8_t lo[1024], hi[1024];   // per code the level numbers of its weights, 2 (IQ2) or 3 (IQ3) bits each: bits 0-7 and 8-15
    std::uint8_t level[64];            // magnitude of level (i & 3) or (i & 7)
    std::uint8_t mag[16384];           // IQ1: signed bytes g / shift + 1
    float unit = 1.0f;
    int codes = 0;
};

// false: the format has no codebook, or the codebook breaks a rule above.
inline bool register_codebook(Fmt f, const std::uint8_t* mag, float unit, Codebook* out) {
    const bool iq3 = f == Fmt::kIQ3XXS || f == Fmt::kIQ3S;
    const int per = iq3 ? 4 : 8, bits = iq3 ? 3 : 2, max_levels = 1 << bits;
    const int codes = f == Fmt::kIQ2XXS || f == Fmt::kIQ3XXS ? 256 : f == Fmt::kIQ2XS || f == Fmt::kIQ3S ? 512 : f == Fmt::kIQ2S ? 1024 : 0;
    if (codes == 0) return false;
    std::memset(static_cast<void*>(out), 0, sizeof *out);
    std::uint8_t level[8] = {};
    int levels = 0;
    for (int c = 0; c < codes; ++c) {
        unsigned packed = 0;
        for (int j = 0; j < per; ++j) {
            const std::uint8_t v = mag[c * per + j];
            if (v < 1 || v > 63) return false;
            int l = 0;
            while (l < levels && level[l] != v) ++l;
            if (l == levels) {
                if (levels == max_levels) return false;
                level[levels++] = v;
            }
            packed |= static_cast<unsigned>(l) << (bits * j);
        }
        out->lo[c] = static_cast<std::uint8_t>(packed);
        out->hi[c] = static_cast<std::uint8_t>(packed >> 8);
    }
    for (int i = 0; i < 64; ++i) out->level[i] = level[i & (max_levels - 1)];
    std::memcpy(out->mag, mag, static_cast<std::size_t>(codes) * per);
    out->unit = unit;
    out->codes = codes;
    return true;
}

// IQ1_S and IQ1_M. grid: 2048 x 8 values of -1, 0, +1; 1 / shift has to be a whole number below 126 (it is 8).
inline bool register_ternary(const std::int8_t* grid, float shift, Codebook* out) {
    const int n = shift > 0.0f ? static_cast<int>(1.0f / shift + 0.5f) : 0;
    if (n < 1 || n > 125 || static_cast<float>(n) * shift != 1.0f) return false;
    std::memset(static_cast<void*>(out), 0, sizeof *out);
    for (int i = 0; i < 2048 * 8; ++i) {
        if (grid[i] < -1 || grid[i] > 1) return false;
        out->mag[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(n * grid[i] + 1));  // with a negative shift the weight is 2 less
    }
    out->unit = shift;
    out->codes = 2048;
    return true;
}

// M activation rows. q[m]: K signed bytes (Q8_1), or w[m]: K int16 (16 bits, the more exact form) in SPLIT order: of every 64 values first the 32 with even,
// then the 32 with odd position; split64() does that. scale[m]: one factor per 32 values; off[m]: scale * sum of the 32 integers (only Q4_K reads it).
struct ActRows {
    const std::int8_t* q[kMaxRowsX];
    const std::int16_t* w[kMaxRowsX];
    const float* scale[kMaxRowsX];
    const float* off[kMaxRowsX];
};

inline void split64(const std::int16_t* from, std::int16_t* to, int K) {
    for (int i = 0; i < K; ++i) to[(i & ~63) + ((i & 63) >> 1) + (i & 1 ? 32 : 0)] = from[i];
}

namespace detail {

inline std::uint32_t u32_at(const void* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline std::uint64_t u64_at(const void* p) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
constexpr int kAhead = 1024;  // software prefetch distance in bytes; the hardware prefetcher stops at every 4 KB page

// ============================================================================
// AVX2
// ============================================================================
STRATA_CPU_AVX2 STRATA_CPU_INLINE float half_at(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v)));
}
STRATA_CPU_AVX2 STRATA_CPU_INLINE float hsum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}
// The even parity bit of the low seven bits of every byte goes into bit 7. Bit 7 has to be zero on entry.
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i add_parity(__m256i x) {
    const __m256i lut = _mm256_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0, 0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
    const __m256i nib = _mm256_set1_epi8(15);
    const __m256i p = _mm256_xor_si256(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, nib)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), nib)));
    return _mm256_or_si256(x, p);
}
// Eight words with four 7-bit sign fields each to eight times four sign bytes.
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i signs_7x4(__m256i v) {
    const __m256i a = _mm256_and_si256(v, _mm256_set1_epi32(0x7F)), b = _mm256_and_si256(_mm256_slli_epi32(v, 1), _mm256_set1_epi32(0x7F00));
    const __m256i c = _mm256_and_si256(_mm256_slli_epi32(v, 2), _mm256_set1_epi32(0x7F0000)), d = _mm256_and_si256(_mm256_slli_epi32(v, 3), _mm256_set1_epi32(0x7F000000));
    return add_parity(_mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d)));
}
// 32 sign bits to bytes: +1, or -1 where the bit is set.
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i sign_bytes(const std::uint32_t* bits) {
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i v = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(bits))), spread);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit), _mm256_set1_epi8(1));
}
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i load_4x8(const std::uint8_t* mag, unsigned a, unsigned b, unsigned c, unsigned d) {
    const __m128i l = _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mag + 8 * a))), reinterpret_cast<const __m64*>(mag + 8 * b)));
    const __m128i h = _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mag + 8 * c))), reinterpret_cast<const __m64*>(mag + 8 * d)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1);
}
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m128i load_4x4(const std::uint8_t* mag, unsigned a, unsigned b, unsigned c, unsigned d) {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(u32_at(mag + 4 * a)));
    v = _mm_insert_epi32(v, static_cast<int>(u32_at(mag + 4 * b)), 1);
    v = _mm_insert_epi32(v, static_cast<int>(u32_at(mag + 4 * c)), 2);
    return _mm_insert_epi32(v, static_cast<int>(u32_at(mag + 4 * d)), 3);
}

// Everything that differs between the formats: magnitudes of group g (32 weights), and per block the sign bits and the integer scales.
struct Block2 {
    alignas(32) std::uint32_t sign[8];     // per group: 32 sign bits. IQ1: 0 or -2 in every byte, for the group (IQ1_S) or one byte per code (IQ1_M)
    alignas(32) std::uint32_t mult[8];     // per group: 2 s + 1, twice as int16
    alignas(32) std::uint8_t half[16];     // IQ2_XS, IQ2_S: 2 s + 1 per 16 weights
    std::uint16_t code[32];                // IQ2_XS, IQ2_S, IQ1
};

// Four words with four 3-bit fields each (bits 0-2, 3-5, 6-8, 9-11) to sixteen words.
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i fields_3x4(__m128i words) {
    const __m256i v = _mm256_shuffle_epi8(_mm256_cvtepu16_epi64(words), _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9, 0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9));
    return _mm256_srli_epi16(_mm256_mullo_epi16(v, _mm256_setr_epi16(8192, 1024, 128, 16, 8192, 1024, 128, 16, 8192, 1024, 128, 16, 8192, 1024, 128, 16)), 13);
}
// IQ1: what to add to the 32 signed bytes of group g.
template <Fmt F>
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i shift_bytes(const std::uint32_t* sign, int g) {
    if constexpr (F == Fmt::kIQ1S) {
        return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(sign + g)));
    } else {
        const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        return _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(sign + g))), spread);
    }
}

template <Fmt F>
STRATA_CPU_AVX2 STRATA_CPU_INLINE void open_block(const std::uint8_t* b, Block2& o) {
    const __m256i one = _mm256_set1_epi32(1);
    if constexpr (F == Fmt::kIQ1S || F == Fmt::kIQ1M) {
        const __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + (F == Fmt::kIQ1S ? 2 : 0)));
        __m256i h0, h1;  // bits 8-10 of the 32 codes, as words
        if constexpr (F == Fmt::kIQ1S) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 34));
            h0 = fields_3x4(h);
            h1 = fields_3x4(_mm_srli_si128(h, 8));
            const __m256i v = _mm256_cvtepi16_epi32(h), s = _mm256_and_si256(_mm256_srli_epi32(v, 12), _mm256_set1_epi32(7)), k = _mm256_or_si256(_mm256_add_epi32(s, s), one);
            _mm256_store_si256(reinterpret_cast<__m256i*>(o.mult), _mm256_or_si256(k, _mm256_slli_epi32(k, 16)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(o.sign), _mm256_and_si256(_mm256_srai_epi32(v, 31), _mm256_set1_epi8(-2)));  // per group: 0, or -2 in every byte
        } else {
            const __m128i n = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 32)), nib = _mm_set1_epi8(15);
            const __m128i a = _mm_and_si128(n, nib), c = _mm_and_si128(_mm_srli_epi16(n, 4), nib);
            const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(a, c)), _mm_unpackhi_epi8(a, c), 1);  // one nibble per code
            const __m256i high = _mm256_and_si256(v, _mm256_set1_epi8(7));
            h0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(high));
            h1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(high, 1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(o.sign), _mm256_and_si256(_mm256_cmpgt_epi8(v, _mm256_set1_epi8(7)), _mm256_set1_epi8(-2)));  // per code
            const __m256i s = fields_3x4(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 48)));
            const __m128i k = _mm_packus_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            _mm_store_si128(reinterpret_cast<__m128i*>(o.half), _mm_or_si128(_mm_add_epi8(k, k), _mm_set1_epi8(1)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.code), _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(low)), _mm256_slli_epi16(h0, 8)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.code + 16), _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(low, 1)), _mm256_slli_epi16(h1, 8)));
    } else if constexpr (F == Fmt::kIQ2XXS || F == Fmt::kIQ3XXS) {
        __m256i v;
        if constexpr (F == Fmt::kIQ2XXS) {
            const __m256 a = _mm256_loadu_ps(reinterpret_cast<const float*>(b + 2)), c = _mm256_loadu_ps(reinterpret_cast<const float*>(b + 34));
            v = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, c, 0xDD)), 0xD8);
        } else {
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 66));
        }
        const __m256i s = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(v, 28), 1), one);
        _mm256_store_si256(reinterpret_cast<__m256i*>(o.mult), _mm256_or_si256(s, _mm256_slli_epi32(s, 16)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(o.sign), signs_7x4(v));
    } else if constexpr (F == Fmt::kIQ3S) {
        std::memcpy(o.sign, b + 74, 32);
        for (int g = 0; g < 8; ++g) o.mult[g] = (2u * ((b[106 + g / 2] >> (4 * (g & 1))) & 15u) + 1u) * 0x10001u;
    } else {
        const __m128i n = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + (F == Fmt::kIQ2S ? 74 : 66)));
        const __m128i s = _mm_and_si128(_mm_unpacklo_epi8(n, _mm_srli_epi16(n, 4)), _mm_set1_epi8(15));
        _mm_store_si128(reinterpret_cast<__m128i*>(o.half), _mm_or_si128(_mm_add_epi8(s, s), _mm_set1_epi8(1)));
        if constexpr (F == Fmt::kIQ2S) {
            std::memcpy(o.sign, b + 34, 32);
            const __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
            const __m256i high = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 66))),
                                                     _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7));
            // Bits 2 i and 2 i + 1 of a byte belong to its i-th code: a 16-bit product moves them to bits 8 and 9 (or 0 and 1 of the high byte).
            const __m256i sel = _mm256_and_si256(high, _mm256_set1_epi32(static_cast<int>(0xC0300C03u)));
            const __m256i e = _mm256_mullo_epi16(_mm256_unpacklo_epi8(sel, _mm256_setzero_si256()), _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4));
            const __m256i f = _mm256_mullo_epi16(_mm256_unpackhi_epi8(sel, _mm256_setzero_si256()), _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4));
            const __m256i l = _mm256_or_si256(_mm256_unpacklo_epi8(low, _mm256_setzero_si256()), e), h = _mm256_or_si256(_mm256_unpackhi_epi8(low, _mm256_setzero_si256()), f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.code), _mm256_permute2x128_si256(l, h, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.code + 16), _mm256_permute2x128_si256(l, h, 0x31));
        } else {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2)), c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 34));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.code), _mm256_and_si256(a, _mm256_set1_epi16(511)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.code + 16), _mm256_and_si256(c, _mm256_set1_epi16(511)));
            const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(c, 9)), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(o.sign), add_parity(p));
        }
    }
}

template <Fmt F>
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i magnitudes(const std::uint8_t* b, const Block2& o, const std::uint8_t* mag, int g) {
    if constexpr (F == Fmt::kIQ2XXS) {
        const std::uint8_t* c = b + 2 + 8 * g;
        return load_4x8(mag, c[0], c[1], c[2], c[3]);
    } else if constexpr (F == Fmt::kIQ2XS || F == Fmt::kIQ2S || F == Fmt::kIQ1S || F == Fmt::kIQ1M) {
        const std::uint16_t* c = o.code + 4 * g;
        return load_4x8(mag, c[0], c[1], c[2], c[3]);
    } else {
        const std::uint8_t* c = b + 2 + 8 * g;
        const unsigned h = F == Fmt::kIQ3S ? b[66 + g] : 0u;
        const __m128i l = load_4x4(mag, c[0] | (h << 8 & 256u), c[1] | (h << 7 & 256u), c[2] | (h << 6 & 256u), c[3] | (h << 5 & 256u));
        const __m128i u = load_4x4(mag, c[4] | (h << 4 & 256u), c[5] | (h << 3 & 256u), c[6] | (h << 2 & 256u), c[7] | (h << 1 & 256u));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(l), u, 1);
    }
}

STRATA_CPU_AVX2 STRATA_CPU_INLINE float block_scale(Fmt f, const std::uint8_t* b) {
    if (f != Fmt::kIQ1M) return half_at(b);
    const std::uint64_t u = u64_at(b + 48);  // the half lies in the top bits of the four scale words, lowest part first
    const std::uint64_t h = (u >> 12 & 0xF) | (u >> 24 & 0xF0) | (u >> 36 & 0xF00) | (u >> 48 & 0xF000);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}
// 32 weights as signed bytes times int16 values in split order: the eight sums of four products.
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256i dot16(__m256i even, __m256i odd, const std::int16_t* x) {
    return _mm256_add_epi32(_mm256_madd_epi16(even, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))), _mm256_madd_epi16(odd, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32))));
}

template <Fmt F, int M, bool W16>
STRATA_CPU_AVX2 inline void rows_avx2(const std::uint8_t* first, std::size_t stride, int rows, int K, const ActRows& x, const Codebook& book, float* const* y) {
    const int blocks = K / 256;
    const std::size_t bytes = block_bytes(F);
    for (int n = 0; n < rows; ++n) {
        const std::uint8_t* w = first + n * stride;
        __m256 total[M];
        for (int m = 0; m < M; ++m) total[m] = _mm256_setzero_ps();
        for (int b = 0; b < blocks; ++b, w += bytes) {
            _mm_prefetch(reinterpret_cast<const char*>(w + kAhead), _MM_HINT_T0);
            if (bytes > 64) _mm_prefetch(reinterpret_cast<const char*>(w + kAhead + 64), _MM_HINT_T0);
            const __m256 d = _mm256_set1_ps(block_scale(F, w) * (F == Fmt::kQ4K ? 1.0f : book.unit));
            __m256 acc[M];
            for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
            if constexpr (F == Fmt::kQ4K) {
                // The 6-bit fields: bytes 0-3 and 4-7 hold the low four in bits 0-5 and two high bits of the upper four, bytes 8-11 the rest.
                const std::uint32_t a = u32_at(w + 4), c = u32_at(w + 8), e = u32_at(w + 12);
                const std::uint64_t scale = (a & 0x3F3F3F3Fu) | static_cast<std::uint64_t>((e & 0x0F0F0F0Fu) | (a >> 2 & 0x30303030u)) << 32;
                const std::uint64_t low = (c & 0x3F3F3F3Fu) | static_cast<std::uint64_t>((e >> 4 & 0x0F0F0F0Fu) | (c >> 2 & 0x30303030u)) << 32;
                alignas(32) std::uint32_t mult[8];
                const __m256i s = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(scale)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(mult), _mm256_or_si256(s, _mm256_slli_epi32(s, 16)));
                const __m256 min = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(low)))), _mm256_set1_ps(-half_at(w + 2)));
                const __m256i nib = _mm256_set1_epi8(15);
                for (int g = 0; g < 8; g += 2) {
                    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16 + 16 * g));
                    const __m256i v[2] = {_mm256_and_si256(q, nib), _mm256_and_si256(_mm256_srli_epi16(q, 4), nib)};
                    for (int i = 0; i < 2; ++i) {
                        const __m256i mu = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(mult + g + i)));
                        if constexpr (W16) {
                            const __m256i even = _mm256_and_si256(v[i], _mm256_set1_epi16(255)), odd = _mm256_srli_epi16(v[i], 8);
                            const __m256 f = _mm256_cvtepi32_ps(_mm256_and_si256(mu, _mm256_set1_epi32(63)));
                            for (int m = 0; m < M; ++m)
                                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot16(even, odd, x.w[m] + 256 * b + 32 * g + 16 * i)), _mm256_mul_ps(f, _mm256_broadcast_ss(x.scale[m] + 8 * b + g + i)), acc[m]);
                        } else {
                            for (int m = 0; m < M; ++m) {
                                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(v[i], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q[m] + 256 * b + 32 * (g + i)))), mu);
                                acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(x.scale[m] + 8 * b + g + i), acc[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < M; ++m) total[m] = _mm256_fmadd_ps(min, _mm256_loadu_ps(x.off[m] + 8 * b), total[m]);
            } else {
                Block2 o;
                open_block<F>(w, o);
                constexpr bool kTernary = F == Fmt::kIQ1S || F == Fmt::kIQ1M, kHalves = F == Fmt::kIQ2XS || F == Fmt::kIQ2S || F == Fmt::kIQ1M;
                alignas(32) float f[M][kHalves ? 16 : 8];  // W16: (2 s + 1) * scale of x, because the integer product could overflow 16 bits
                if constexpr (W16) {
                    if constexpr (kHalves) {
                        const __m128i h = _mm_load_si128(reinterpret_cast<const __m128i*>(o.half));
                        const __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h)), c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h, 8)));
                        for (int m = 0; m < M; ++m) {
                            const __m256 s = _mm256_loadu_ps(x.scale[m] + 8 * b), l = _mm256_unpacklo_ps(s, s), u = _mm256_unpackhi_ps(s, s);
                            _mm256_store_ps(f[m], _mm256_mul_ps(a, _mm256_permute2f128_ps(l, u, 0x20)));
                            _mm256_store_ps(f[m] + 8, _mm256_mul_ps(c, _mm256_permute2f128_ps(l, u, 0x31)));
                        }
                    } else {
                        const __m256 a = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(o.mult)), _mm256_set1_epi32(255)));
                        for (int m = 0; m < M; ++m) _mm256_store_ps(f[m], _mm256_mul_ps(a, _mm256_loadu_ps(x.scale[m] + 8 * b)));
                    }
                }
                for (int g = 0; g < 8; ++g) {
                    __m256i v = magnitudes<F>(w, o, book.mag, g), sign;  // v * sign = the weights in signed bytes
                    if constexpr (kTernary) {
                        sign = _mm256_add_epi8(v, shift_bytes<F>(o.sign, g));  // never zero
                        v = _mm256_abs_epi8(sign);
                    } else {
                        sign = sign_bytes(o.sign + g);
                    }
                    if constexpr (W16) {
                        const __m256i sv = kTernary ? sign : _mm256_sign_epi8(v, sign);
                        const __m256i even = _mm256_srai_epi16(_mm256_slli_epi16(sv, 8), 8), odd = _mm256_srai_epi16(sv, 8);
                        for (int m = 0; m < M; ++m) {
                            __m256 k;
                            if constexpr (kHalves) k = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_broadcast_ss(f[m] + 2 * g)), _mm_broadcast_ss(f[m] + 2 * g + 1), 1);
                            else k = _mm256_broadcast_ss(f[m] + g);
                            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot16(even, odd, x.w[m] + 256 * b + 64 * (g >> 1) + 16 * (g & 1))), k, acc[m]);
                        }
                    } else {
                    __m256i mu;
                    if constexpr (kHalves) {
                        const __m256i pick = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(0x8000 | (2 * g)))), _mm_set1_epi16(static_cast<short>(0x8000 | (2 * g + 1))), 1);
                        mu = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(o.half))), pick);
                    } else {
                        mu = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(o.mult + g)));
                    }
                    for (int m = 0; m < M; ++m) {
                        const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q[m] + 256 * b + 32 * g)), sign);
                        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(v, xs), mu);
                        acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(x.scale[m] + 8 * b + g), acc[m]);
                    }
                    }
                }
            }
            for (int m = 0; m < M; ++m) total[m] = _mm256_fmadd_ps(acc[m], d, total[m]);
        }
        for (int m = 0; m < M; ++m) y[m][n] = hsum8(total[m]);
    }
}

// ============================================================================
// AVX-512 with VBMI, VNNI and GFNI
// ============================================================================
struct alignas(64) Vbmi {
    std::uint16_t word[4][32];      // [q]: words 8 q + j to every word of 64-bit lane j
    std::uint32_t pair[4][16];      // [q]: IQ3: 32-bit lanes 4 q + 0..3 of the first and of the second source, each to one 64-bit lane
    std::uint32_t group[8][16];     // [i]: factors 2 i and 2 i + 1, eight times each
    std::uint32_t quarter[4][16];   // [q]: factors 4 q .. 4 q + 3, four times each
    std::uint8_t shift2[64], shift3[64], sign[64], even[64], odd[64];
    constexpr Vbmi() : word(), pair(), group(), quarter(), shift2(), shift3(), sign(), even(), odd() {
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 32; ++i) word[q][i] = static_cast<std::uint16_t>(8 * q + i / 4);
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 16; ++i) {
                pair[q][i] = static_cast<std::uint32_t>(4 * q + (i / 2) % 4 + (i >= 8 ? 16 : 0));
                quarter[q][i] = static_cast<std::uint32_t>(4 * q + i / 4);
            }
        for (int g = 0; g < 8; ++g)
            for (int i = 0; i < 16; ++i) group[g][i] = static_cast<std::uint32_t>(2 * g + i / 8);
        for (int i = 0; i < 64; ++i) {
            const int j = i % 8;
            even[i] = static_cast<std::uint8_t>(2 * i);
            odd[i] = static_cast<std::uint8_t>(2 * i + 1);
            shift2[i] = static_cast<std::uint8_t>(2 * j);
            shift3[i] = static_cast<std::uint8_t>(j < 4 ? 3 * j : 16 + 3 * (j - 4));
            sign[i] = static_cast<std::uint8_t>(j < 4 ? 7 * j : 32 + 7 * (j - 4));
        }
    }
};
inline constexpr Vbmi kVbmi{};
constexpr long long kParity = 0x010204081020407FLL;   // GF(2) matrix: bits 0-6 stay, bit 7 = parity of bits 0-6
constexpr long long kParity1 = 0x02040810204080FELL;  // the same for a field in bits 1-7

STRATA_CPU_VBMI STRATA_CPU_INLINE __m512i tab(const std::uint8_t* t, int i) { return _mm512_load_si512(t + 64 * i); }
STRATA_CPU_VBMI STRATA_CPU_INLINE __m512i look128(const std::uint8_t* t, int i, __m512i c) { return _mm512_permutex2var_epi8(tab(t, 2 * i), c, tab(t, 2 * i + 1)); }
STRATA_CPU_VBMI STRATA_CPU_INLINE __m512i look256(const std::uint8_t* t, int i, __m512i c, __mmask64 b7) { return _mm512_mask_blend_epi8(b7, look128(t, 2 * i, c), look128(t, 2 * i + 1, c)); }
STRATA_CPU_VBMI STRATA_CPU_INLINE __m512i look512(const std::uint8_t* t, int i, __m512i c, __mmask64 b7, __mmask64 b8) {
    return _mm512_mask_blend_epi8(b8, look256(t, 2 * i, c, b7), look256(t, 2 * i + 1, c, b7));
}
STRATA_CPU_VBMI STRATA_CPU_INLINE __m512 floats(__m512i s) { return _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_add_epi32(s, s), _mm512_set1_epi32(1))); }  // 2 s + 1

// 64 weights with M activation rows. f: one factor per 32-bit lane and row. The positions of the 16 sums are the same for both activation forms.
template <int M, bool W16>
STRATA_CPU_VBMI STRATA_CPU_INLINE void mac64(__m512i v, __mmask64 neg, const ActRows& x, std::size_t at, const __m512* f, const std::uint32_t* pick, __m512* acc) {
    const __m512i p = _mm512_load_si512(pick);
    if constexpr (W16) {
        v = _mm512_mask_sub_epi8(v, neg, _mm512_setzero_si512(), v);
        const __m512i even = _mm512_srai_epi16(_mm512_slli_epi16(v, 8), 8), odd = _mm512_srai_epi16(v, 8);
        for (int m = 0; m < M; ++m) {
            const __m512i s = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(_mm512_setzero_si512(), even, _mm512_loadu_si512(x.w[m] + at)), odd, _mm512_loadu_si512(x.w[m] + at + 32));
            acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_permutexvar_ps(p, f[m]), acc[m]);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            __m512i q = _mm512_loadu_si512(x.q[m] + at);
            q = _mm512_mask_sub_epi8(q, neg, _mm512_setzero_si512(), q);
            const __m512 sum = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), v, q));
            acc[m] = _mm512_fmadd_ps(sum, _mm512_permutexvar_ps(p, f[m]), acc[m]);
        }
    }
}

// Formats with 32 codes per block run two rows at a time, so that one permutation serves 64 codes.
template <Fmt F, int M, bool W16>
STRATA_CPU_VBMI inline void rows_vbmi(const std::uint8_t* first, std::size_t stride, int rows, int K, const ActRows& x, const Codebook& book, float* const* y) {
    const int blocks = K / 256;
    const std::size_t bytes = block_bytes(F);
    const __m512i level = _mm512_load_si512(book.level), shift2 = _mm512_load_si512(kVbmi.shift2), shift3 = _mm512_load_si512(kVbmi.shift3);
    if constexpr (F == Fmt::kIQ2XXS || F == Fmt::kIQ2XS || F == Fmt::kIQ2S) {
        for (int n = 0; n < rows; n += 2) {
            const std::uint8_t* w = first + n * stride;
            __m512 acc[2][M];
            for (int m = 0; m < M; ++m) acc[0][m] = acc[1][m] = _mm512_setzero_ps();
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t *r0 = w + b * bytes, *r1 = r0 + stride;
                _mm_prefetch(reinterpret_cast<const char*>(r1 + kAhead), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + kAhead + 64), _MM_HINT_T0);
                const float d0 = half_at(r0) * book.unit, d1 = half_at(r1) * book.unit;
                alignas(64) std::uint64_t neg[8];
                __m512i lo, hi;
                if constexpr (F == Fmt::kIQ2XXS) {
                    const __m512 a = _mm512_loadu_ps(r0 + 2), c = _mm512_loadu_ps(r1 + 2);
                    const __m512i code = _mm512_castps_si512(_mm512_shuffle_ps(a, c, 0x88)), v = _mm512_castps_si512(_mm512_shuffle_ps(a, c, 0xDD));
                    const __mmask64 b7 = _mm512_movepi8_mask(code);
                    lo = look256(book.lo, 0, code, b7);
                    hi = look256(book.hi, 0, code, b7);
                    _mm512_store_si512(neg, _mm512_gf2p8affine_epi64_epi8(_mm512_multishift_epi64_epi8(_mm512_load_si512(kVbmi.sign), v), _mm512_set1_epi64(kParity), 0));
                    // 128-bit lane L of code, v and u: groups 2 L and 2 L + 1 of row 0, then the same of row 1.
                    const __m512 s = _mm512_mul_ps(floats(_mm512_srli_epi32(v, 28)), _mm512_castpd_ps(_mm512_mask_blend_pd(0xAA, _mm512_castps_pd(_mm512_set1_ps(d0)), _mm512_castps_pd(_mm512_set1_ps(d1)))));
                    __m512 f[M];
                    for (int m = 0; m < M; ++m) {
                        const __m512i order = _mm512_setr_epi32(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7);
                        f[m] = _mm512_mul_ps(s, _mm512_permutexvar_ps(order, _mm512_castps256_ps512(_mm256_loadu_ps(x.scale[m] + 8 * b))));
                    }
                    const __m512i u[2] = {_mm512_unpacklo_epi8(lo, hi), _mm512_unpackhi_epi8(lo, hi)};
                    for (int r = 0; r < 2; ++r)
                        for (int q = 0; q < 4; ++q) {
                            const __m512i t = _mm512_permutexvar_epi16(_mm512_load_si512(kVbmi.word[q]), u[r]);
                            const __m512i mag = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift2, t), level);
                            mac64<M, W16>(mag, _load_mask64(reinterpret_cast<__mmask64*>(neg + 2 * q + r)), x, 256 * static_cast<std::size_t>(b) + 64 * q, f, kVbmi.group[2 * q + r], acc[r]);
                        }
                } else {
                    __m512i code;
                    __mmask64 b8;
                    const std::uint8_t *sc0, *sc1;
                    if constexpr (F == Fmt::kIQ2S) {
                        code = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 2))), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 2)), 1);
                        std::memcpy(neg, r0 + 34, 32);
                        std::memcpy(neg + 4, r1 + 34, 32);
                        const std::uint64_t h0 = u64_at(r0 + 66), h1 = u64_at(r1 + 66);
                        b8 = _pext_u64(h0, 0x5555555555555555ULL) | _pext_u64(h1, 0x5555555555555555ULL) << 32;
                        const __mmask64 b9 = _pext_u64(h0, 0xAAAAAAAAAAAAAAAAULL) | _pext_u64(h1, 0xAAAAAAAAAAAAAAAAULL) << 32, b7 = _mm512_movepi8_mask(code);
                        lo = _mm512_mask_blend_epi8(b9, look512(book.lo, 0, code, b7, b8), look512(book.lo, 1, code, b7, b8));
                        hi = _mm512_mask_blend_epi8(b9, look512(book.hi, 0, code, b7, b8), look512(book.hi, 1, code, b7, b8));
                        sc0 = r0 + 74;
                        sc1 = r1 + 74;
                    } else {
                        const __m512i a = _mm512_loadu_si512(r0 + 2), c = _mm512_loadu_si512(r1 + 2);
                        code = _mm512_permutex2var_epi8(a, _mm512_load_si512(kVbmi.even), c);
                        const __m512i odd = _mm512_permutex2var_epi8(a, _mm512_load_si512(kVbmi.odd), c);
                        b8 = _mm512_test_epi8_mask(odd, _mm512_set1_epi8(1));
                        const __mmask64 b7 = _mm512_movepi8_mask(code);
                        lo = look512(book.lo, 0, code, b7, b8);
                        hi = look512(book.hi, 0, code, b7, b8);
                        _mm512_store_si512(neg, _mm512_gf2p8affine_epi64_epi8(odd, _mm512_set1_epi64(kParity1), 0));
                        sc0 = r0 + 66;
                        sc1 = r1 + 66;
                    }
                    const __m512i u[2] = {_mm512_unpacklo_epi8(lo, hi), _mm512_unpackhi_epi8(lo, hi)};
                    for (int r = 0; r < 2; ++r) {
                        const __m128i nb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r ? sc1 : sc0));
                        const __m128i nibbles = _mm_and_si128(_mm_unpacklo_epi8(nb, _mm_srli_epi16(nb, 4)), _mm_set1_epi8(15));
                        const __m512 s = _mm512_mul_ps(floats(_mm512_cvtepu8_epi32(nibbles)), _mm512_set1_ps(r ? d1 : d0));
                        __m512 f[M];
                        for (int m = 0; m < M; ++m) {
                            const __m512i order = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
                            f[m] = _mm512_mul_ps(s, _mm512_permutexvar_ps(order, _mm512_castps256_ps512(_mm256_loadu_ps(x.scale[m] + 8 * b))));
                        }
                        for (int q = 0; q < 4; ++q) {  // codes 8 q .. 8 q + 7 of row r: lane 2 r + q / 2 of the lower or upper half
                            const __m512i t = _mm512_permutexvar_epi16(_mm512_load_si512(kVbmi.word[2 * r + q / 2]), u[q & 1]);
                            const __m512i mag = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift2, t), level);
                            mac64<M, W16>(mag, _load_mask64(reinterpret_cast<__mmask64*>(neg + 4 * r + q)), x, 256 * static_cast<std::size_t>(b) + 64 * q, f, kVbmi.quarter[q], acc[r]);
                        }
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                y[m][n] = _mm512_reduce_add_ps(acc[0][m]);
                y[m][n + 1] = _mm512_reduce_add_ps(acc[1][m]);
            }
        }
    } else {
        for (int n = 0; n < rows; ++n) {
            const std::uint8_t* w = first + n * stride;
            __m512 acc[M];
            for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
            for (int b = 0; b < blocks; ++b, w += bytes) {
                _mm_prefetch(reinterpret_cast<const char*>(w + kAhead), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w + kAhead + 64), _MM_HINT_T0);
                const std::size_t at = 256 * static_cast<std::size_t>(b);
                if constexpr (F == Fmt::kQ4K) {
                    const std::uint32_t a = u32_at(w + 4), c = u32_at(w + 8), e = u32_at(w + 12);
                    const std::uint64_t scale = (a & 0x3F3F3F3Fu) | static_cast<std::uint64_t>((e & 0x0F0F0F0Fu) | (a >> 2 & 0x30303030u)) << 32;
                    const std::uint64_t low = (c & 0x3F3F3F3Fu) | static_cast<std::uint64_t>((e >> 4 & 0x0F0F0F0Fu) | (c >> 2 & 0x30303030u)) << 32;
                    const __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(scale)))), _mm256_set1_ps(half_at(w)));
                    const __m256 min = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(low)))), _mm256_set1_ps(-half_at(w + 2)));
                    __m512 f[M];
                    for (int m = 0; m < M; ++m) {
                        f[m] = _mm512_castps256_ps512(_mm256_mul_ps(s, _mm256_loadu_ps(x.scale[m] + 8 * b)));
                        acc[m] = _mm512_add_ps(acc[m], _mm512_zextps256_ps512(_mm256_mul_ps(min, _mm256_loadu_ps(x.off[m] + 8 * b))));
                    }
                    for (int q = 0; q < 4; ++q) {
                        const __m512i v = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16 + 32 * q)));
                        const __m512i nib = _mm512_and_si512(_mm512_srlv_epi64(v, _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4)), _mm512_set1_epi8(15));
                        mac64<M, W16>(nib, 0, x, at + 64 * q, f, kVbmi.group[q], acc);
                    }
                } else {
                    const __m512i code = _mm512_loadu_si512(w + 2);
                    const __mmask64 b7 = _mm512_movepi8_mask(code);
                    alignas(32) std::uint64_t neg[4];
                    __m512i lo, hi;
                    __m256i s;
                    if constexpr (F == Fmt::kIQ3XXS) {
                        lo = look256(book.lo, 0, code, b7);
                        hi = look256(book.hi, 0, code, b7);
                        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 66));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(neg), _mm256_gf2p8affine_epi64_epi8(_mm256_multishift_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kVbmi.sign)), v), _mm256_set1_epi64x(kParity), 0));
                        s = _mm256_srli_epi32(v, 28);
                    } else {
                        const __mmask64 b8 = u64_at(w + 66);
                        lo = look512(book.lo, 0, code, b7, b8);
                        hi = look512(book.hi, 0, code, b7, b8);
                        std::memcpy(neg, w + 74, 32);
                        const __m128i nb = _mm_cvtsi32_si128(static_cast<int>(u32_at(w + 106)));
                        s = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_unpacklo_epi8(nb, _mm_srli_epi16(nb, 4)), _mm_set1_epi8(15)));
                    }
                    const __m256 sf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_add_epi32(s, s), _mm256_set1_epi32(1))), _mm256_set1_ps(half_at(w) * book.unit));
                    __m512 f[M];
                    for (int m = 0; m < M; ++m) f[m] = _mm512_castps256_ps512(_mm256_mul_ps(sf, _mm256_loadu_ps(x.scale[m] + 8 * b)));
                    const __m512i u0 = _mm512_unpacklo_epi8(lo, hi), u1 = _mm512_unpackhi_epi8(lo, hi);
                    for (int q = 0; q < 4; ++q) {
                        const __m512i t = _mm512_permutex2var_epi32(u0, _mm512_load_si512(kVbmi.pair[q]), u1);
                        const __m512i mag = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift3, t), level);
                        mac64<M, W16>(mag, _load_mask64(reinterpret_cast<__mmask64*>(neg + q)), x, at + 64 * q, f, kVbmi.group[q], acc);
                    }
                }
            }
            for (int m = 0; m < M; ++m) y[m][n] = _mm512_reduce_add_ps(acc[m]);
        }
    }
}

using RowsFn = void (*)(const std::uint8_t*, std::size_t, int, int, const ActRows&, const Codebook&, float* const*);

template <Fmt F, int M>
inline RowsFn pick_isa(Isa isa, bool wide) {
    if constexpr (F == Fmt::kIQ1S || F == Fmt::kIQ1M) {
        (void)isa;
        return wide ? &rows_avx2<F, M, true> : &rows_avx2<F, M, false>;
    } else {
        if (wide) return isa == Isa::kVbmi512 ? &rows_vbmi<F, M, true> : &rows_avx2<F, M, true>;
        return isa == Isa::kVbmi512 ? &rows_vbmi<F, M, false> : &rows_avx2<F, M, false>;
    }
}
template <int M>
inline RowsFn pick_fmt(Isa isa, Fmt f, bool wide) {
    switch (f) {
        case Fmt::kIQ2XXS: return pick_isa<Fmt::kIQ2XXS, M>(isa, wide);
        case Fmt::kIQ2XS: return pick_isa<Fmt::kIQ2XS, M>(isa, wide);
        case Fmt::kIQ2S: return pick_isa<Fmt::kIQ2S, M>(isa, wide);
        case Fmt::kIQ3XXS: return pick_isa<Fmt::kIQ3XXS, M>(isa, wide);
        case Fmt::kIQ3S: return pick_isa<Fmt::kIQ3S, M>(isa, wide);
        case Fmt::kIQ1S: return pick_isa<Fmt::kIQ1S, M>(isa, wide);
        case Fmt::kIQ1M: return pick_isa<Fmt::kIQ1M, M>(isa, wide);
        default: return pick_isa<Fmt::kQ4K, M>(isa, wide);
    }
}

}  // namespace detail

// y[m][n] = sum over k of W[n][k] * x_m[k] for n = 0 .. rows - 1 and m = 0 .. M - 1. w: row 0; the next row starts stride bytes later (0: right behind).
inline void rows(Isa isa, Fmt f, const std::uint8_t* w, int rows, int K, const ActRows& x, int M, const Codebook& book, float* const* y, std::size_t stride = 0) {
    if (stride == 0) stride = row_bytes(f, K);
    const bool wide = x.w[0] != nullptr;  // int16 activations
    for (int done = 0; done < M;) {
        const int step = M - done >= 4 ? 4 : M - done >= 2 ? 2 : 1;
        const detail::RowsFn fn = step == 4 ? detail::pick_fmt<4>(isa, f, wide) : step == 2 ? detail::pick_fmt<2>(isa, f, wide) : detail::pick_fmt<1>(isa, f, wide);
        if (done == 0) {
            fn(w, stride, rows, K, x, book, y);
        } else {
            ActRows part = {};
            for (int m = 0; m < step; ++m) {
                part.q[m] = x.q[done + m];
                part.w[m] = x.w[done + m];
                part.scale[m] = x.scale[done + m];
                part.off[m] = x.off[done + m];
            }
            fn(w, stride, rows, K, part, book, y + done);
        }
        done += step;
    }
}

// ============================================================================
// Activation between the two matrices, and Q8_1
// ============================================================================
// kSwiGLU: g' = min(g, L), h = g' * sigmoid(g') * clamp(u, -L, L); L may be infinite.   kReLU2: h = max(0, L * tanh(g / L))^2, NemoChonk's soft clamp (L = 16).
enum class Activation : int { kSwiGLU, kReLU2 };

namespace detail {
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256 exp8(__m256 x) {  // relative error about 1e-7 for |x| < 87
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x));
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    for (const float c : {1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
// tanh for y >= 0. Below 0.4 its power series up to y^13 (error below 1e-8 relative), above 1 - 2 / (e^2y + 1), which would lose digits near zero.
STRATA_CPU_AVX2 STRATA_CPU_INLINE __m256 tanh8(__m256 y) {
    const __m256 z = _mm256_mul_ps(y, y), one = _mm256_set1_ps(1.0f);
    __m256 p = _mm256_set1_ps(21844.0f / 6081075.0f);
    for (const float c : {-1382.0f / 155925.0f, 62.0f / 2835.0f, -17.0f / 315.0f, 2.0f / 15.0f, -1.0f / 3.0f}) p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(c));
    const __m256 low = _mm256_fmadd_ps(_mm256_mul_ps(p, z), y, y);
    const __m256 large = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(exp8(_mm256_add_ps(y, y)), one)));
    return _mm256_blendv_ps(large, low, _mm256_cmp_ps(y, _mm256_set1_ps(0.4f), _CMP_LT_OQ));
}
}  // namespace detail

// 32 values of the hidden layer: activation, then the block of Q8_1 (scale = max / 127, round half to even). u is not read for kReLU2.
// w instead of q: 16 bits (scale = max / 32767), written in split order; first says whether the 32 values are the first half of their 64.
STRATA_CPU_AVX2 inline void activate32(Activation kind, float limit, const float* g, const float* u, std::int8_t* q, float* scale, float* off, std::int16_t* w = nullptr, bool first = true) {
    __m256 h[4], top = _mm256_setzero_ps();
    const __m256 lim = _mm256_set1_ps(limit), neg = _mm256_set1_ps(-limit), one = _mm256_set1_ps(1.0f), no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int i = 0; i < 4; ++i) {
        if (kind == Activation::kSwiGLU) {
            const __m256 a = _mm256_min_ps(_mm256_loadu_ps(g + 8 * i), lim);
            const __m256 sig = _mm256_div_ps(a, _mm256_add_ps(one, detail::exp8(_mm256_sub_ps(_mm256_setzero_ps(), a))));
            h[i] = _mm256_mul_ps(sig, _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(u + 8 * i), lim), neg));
        } else {
            const __m256 p = _mm256_mul_ps(lim, detail::tanh8(_mm256_div_ps(_mm256_max_ps(_mm256_loadu_ps(g + 8 * i), _mm256_setzero_ps()), lim)));
            h[i] = _mm256_mul_ps(p, p);
        }
        top = _mm256_max_ps(top, _mm256_and_ps(h[i], no_sign));
    }
    __m128 t = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps(top, 1));
    t = _mm_max_ps(t, _mm_movehl_ps(t, t));
    t = _mm_max_ss(t, _mm_shuffle_ps(t, t, 1));
    const float s = _mm_cvtss_f32(t) / (w ? 32767.0f : 127.0f), inv = s > 0.0f ? 1.0f / s : 0.0f;
    const bool ok = s > 0.0f && inv <= 3.4028234663852886e38f;
    const __m256 f = _mm256_set1_ps(ok ? inv : 0.0f);
    __m256i n[4];
    for (int i = 0; i < 4; ++i) n[i] = _mm256_cvtps_epi32(_mm256_mul_ps(h[i], f));
    const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(n[0], n[1]), _mm256_add_epi32(n[2], n[3]));
    if (w) {
        alignas(32) std::int16_t line[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(line), _mm256_permute4x64_epi64(_mm256_packs_epi32(n[0], n[1]), 0xD8));
        _mm256_store_si256(reinterpret_cast<__m256i*>(line + 16), _mm256_permute4x64_epi64(_mm256_packs_epi32(n[2], n[3]), 0xD8));
        std::int16_t* to = w + (first ? 0 : 16);
        for (int i = 0; i < 16; ++i) {
            to[i] = line[2 * i];
            to[32 + i] = line[2 * i + 1];
        }
    } else {
        const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(n[0], n[1]), _mm256_packs_epi32(n[2], n[3]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
    }
    __m128i c = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    c = _mm_add_epi32(c, _mm_shuffle_epi32(c, 0x4E));
    c = _mm_add_epi32(c, _mm_shuffle_epi32(c, 0xB1));
    *scale = ok ? s : 0.0f;
    *off = *scale * static_cast<float>(_mm_cvtsi128_si32(c));
}

}  // namespace strata::cpu

#undef STRATA_CPU_AVX2
#undef STRATA_CPU_VBMI
#undef STRATA_CPU_INLINE
