// ncx_vision_cpu.cpp - CPU (RAM + all cores) path of the Pixtral vision encoder (see ncx_vision.hpp).
// Numerics follow encode_images() of nemochonk_engine_v31.py: activations are rounded to bf16 at every point where
// the reference stores a bf16 tensor; matmuls accumulate in fp32.
#include "ncx_vision_cpu.hpp"

#include "ncx_pack.hpp"
#include "ncx_vision.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define NCXV_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define NCXV_AVX2
#define NCXV_AVX512
#else
#define NCXV_AVX2 __attribute__((target("avx2,fma")))
#define NCXV_AVX512 __attribute__((target("avx512f")))
#endif
#else
#define NCXV_X86 0
#endif

namespace ncxv {

// ------------------------------------------------------------------------------------------------
// pool
// ------------------------------------------------------------------------------------------------
Pool::Pool(int nthreads) {
    nth = std::max(1, nthreads);
    for (int i = 1; i < nth; ++i) th.emplace_back([this, i]() { worker(i); });
}
Pool::~Pool() {
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
        ++gen;
    }
    cv.notify_all();
    for (auto& t : th) t.join();
}
void Pool::worker(int id) {
    int seen = 0;
    for (;;) {
        const std::function<void(int, int)>* f;
        int n;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return gen != seen; });
            seen = gen;
            if (stop) return;
            f = fn;
            n = total;
        }
        for (int t = next.fetch_add(1); t < n; t = next.fetch_add(1)) (*f)(t, id);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (--busy == 0) cv_done.notify_all();
        }
    }
}
void Pool::run(int ntasks, const std::function<void(int, int)>& f) {
    if (ntasks <= 0) return;
    if (nth == 1 || ntasks == 1) {
        for (int t = 0; t < ntasks; ++t) f(t, 0);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        fn = &f;
        total = ntasks;
        next.store(0);
        busy = nth - 1;
        ++gen;
    }
    cv.notify_all();
    for (int t = next.fetch_add(1); t < ntasks; t = next.fetch_add(1)) f(t, 0);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&]() { return busy == 0; });
}

// ------------------------------------------------------------------------------------------------
// cpu features
// ------------------------------------------------------------------------------------------------
bool avx2_available() {
#if NCXV_X86
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osx = (r[2] >> 27) & 1;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1;
    if (!(fma && osx && avx2)) return false;
    return (_xgetbv(0) & 6) == 6;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
    return false;
#endif
}
static const bool g_avx2 = avx2_available();

static bool avx512_available() {
    if (!g_avx2) return false;
    if (const char* e = std::getenv("NCXV_NO_AVX512"))
        if (e[0] == '1') return false;
#if NCXV_X86
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, 7, 0);
    if (!((r[1] >> 16) & 1)) return false;          // avx512f
    return (_xgetbv(0) & 0xE6) == 0xE6;              // xmm, ymm, opmask, zmm state enabled
#else
    return __builtin_cpu_supports("avx512f");
#endif
#else
    return false;
#endif
}
static const bool g_avx512 = avx512_available();

// ------------------------------------------------------------------------------------------------
// packing
// ------------------------------------------------------------------------------------------------
static float half_to_f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {  // subnormal
            float f = (float)m * (1.0f / 16777216.0f);
            return (h >> 15) ? -f : f;
        }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

#if NCXV_X86
// 16x16 in-register byte transpose: src[r] has 16 bytes for row r (0..15); writes 16 contiguous 16-byte columns to dst.
NCXV_AVX2 static void transpose_16x16_u8(const uint8_t* const rows[16], int8_t* dst) {
    __m128i r[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[i]));
    __m128i t0[16], t1[16], t2[16];
    for (int i = 0; i < 8; ++i) {
        t0[2 * i] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        t0[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        t1[4 * i + 0] = _mm_unpacklo_epi16(t0[4 * i + 0], t0[4 * i + 2]);
        t1[4 * i + 1] = _mm_unpackhi_epi16(t0[4 * i + 0], t0[4 * i + 2]);
        t1[4 * i + 2] = _mm_unpacklo_epi16(t0[4 * i + 1], t0[4 * i + 3]);
        t1[4 * i + 3] = _mm_unpackhi_epi16(t0[4 * i + 1], t0[4 * i + 3]);
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            t2[8 * i + 2 * j] = _mm_unpacklo_epi32(t1[8 * i + j], t1[8 * i + 4 + j]);
            t2[8 * i + 2 * j + 1] = _mm_unpackhi_epi32(t1[8 * i + j], t1[8 * i + 4 + j]);
        }
    }
    for (int j = 0; j < 8; ++j) {
        const __m128i c0 = _mm_unpacklo_epi64(t2[j], t2[8 + j]);
        const __m128i c1 = _mm_unpackhi_epi64(t2[j], t2[8 + j]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(2 * j) * 16), c0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(2 * j + 1) * 16), c1);
    }
}

// 8x8 in-register float transpose: writes 8 rows of 8 floats into dst[k * 16 + j_off .. j_off + 7].
NCXV_AVX2 static inline void transpose_8x8_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                              __m256 r4, __m256 r5, __m256 r6, __m256 r7, float* dst) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    _mm256_storeu_ps(dst + 0 * 16, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * 16, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * 16, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * 16, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * 16, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * 16, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * 16, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * 16, _mm256_permute2f128_ps(s3, s7, 0x31));
}

NCXV_AVX2 static void pack_s8k_avx2(const uint8_t* raw, int N, int K, CpuMat& m) {
    const int spr = K / 256;
    const size_t row_bytes = (size_t)spr * 262;
    for (int nb = 0; nb < N / 16; ++nb) {
        const uint8_t* base = raw + (size_t)nb * 16 * row_bytes;
        for (int b = 0; b < spr; ++b) {
            const uint8_t* p[16];
            for (int j = 0; j < 16; ++j) {
                p[j] = base + (size_t)j * row_bytes + (size_t)b * 262;
                const float D = half_to_f((uint16_t)(p[j][0] | (p[j][1] << 8)));
                for (int g = 0; g < 4; ++g)
                    m.s[((size_t)nb * (K / 64) + (size_t)b * 4 + g) * 16 + j] = D * ((float)p[j][2 + g] * (1.0f / 255.0f));
            }
            int8_t* qd = m.q.data() + ((size_t)nb * K + (size_t)b * 256) * 16;
            for (int t = 0; t < 256; t += 16) {
                const uint8_t* rows[16];
                for (int j = 0; j < 16; ++j) rows[j] = p[j] + 6 + t;
                transpose_16x16_u8(rows, qd + (size_t)t * 16);
            }
        }
    }
}

NCXV_AVX2 static inline __m256 load_bf16_8(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

NCXV_AVX2 static void pack_bf16_avx2(const uint16_t* w, int N, int K, CpuMat& m) {
    const int k8 = K & ~7;
    for (int nb = 0; nb < N / 16; ++nb) {
        float* dst_panel = m.f.data() + (size_t)nb * m.Kp * 16;
        for (int half = 0; half < 16; half += 8) {
            const uint16_t* r0 = w + (size_t)(nb * 16 + half + 0) * K;
            const uint16_t* r1 = w + (size_t)(nb * 16 + half + 1) * K;
            const uint16_t* r2 = w + (size_t)(nb * 16 + half + 2) * K;
            const uint16_t* r3 = w + (size_t)(nb * 16 + half + 3) * K;
            const uint16_t* r4 = w + (size_t)(nb * 16 + half + 4) * K;
            const uint16_t* r5 = w + (size_t)(nb * 16 + half + 5) * K;
            const uint16_t* r6 = w + (size_t)(nb * 16 + half + 6) * K;
            const uint16_t* r7 = w + (size_t)(nb * 16 + half + 7) * K;
            for (int k = 0; k < k8; k += 8) {
                transpose_8x8_ps(load_bf16_8(r0 + k), load_bf16_8(r1 + k), load_bf16_8(r2 + k), load_bf16_8(r3 + k),
                                 load_bf16_8(r4 + k), load_bf16_8(r5 + k), load_bf16_8(r6 + k), load_bf16_8(r7 + k),
                                 dst_panel + (size_t)k * 16 + half);
            }
            for (int k = k8; k < K; ++k) {
                float* d = dst_panel + (size_t)k * 16 + half;
                d[0] = bf16_to_f(r0[k]); d[1] = bf16_to_f(r1[k]); d[2] = bf16_to_f(r2[k]); d[3] = bf16_to_f(r3[k]);
                d[4] = bf16_to_f(r4[k]); d[5] = bf16_to_f(r5[k]); d[6] = bf16_to_f(r6[k]); d[7] = bf16_to_f(r7[k]);
            }
        }
    }
}
#endif

void pack_s8k(const uint8_t* raw, int N, int K, bool fwht, CpuMat& m) {
    m.N = N, m.K = K, m.Kp = K, m.q8 = true, m.fwht = fwht;
    m.q.assign((size_t)N * K, 0);
    m.s.assign((size_t)N * (K / 64), 0.f);
#if NCXV_X86
    if (g_avx2 && (N % 16) == 0 && (K % 256) == 0) {
        pack_s8k_avx2(raw, N, K, m);
        return;
    }
#endif
    const int spr = K / 256;  // superblocks per row
    for (int n = 0; n < N; ++n) {
        const size_t nb = (size_t)(n / 16), j = (size_t)(n % 16);
        for (int b = 0; b < spr; ++b) {
            const uint8_t* p = raw + ((size_t)n * spr + b) * 262;
            const float D = half_to_f((uint16_t)(p[0] | (p[1] << 8)));
            for (int g = 0; g < 4; ++g) m.s[(nb * (K / 64) + (size_t)b * 4 + g) * 16 + j] = D * ((float)p[2 + g] * (1.0f / 255.0f));
            int8_t* qd = m.q.data() + (nb * K + (size_t)b * 256) * 16 + j;
            for (int t = 0; t < 256; ++t) qd[(size_t)t * 16] = (int8_t)p[6 + t];
        }
    }
}

void pack_bf16(const uint16_t* w, int N, int K, CpuMat& m) {
    m.N = N, m.K = K, m.Kp = (K + 63) / 64 * 64, m.q8 = false, m.fwht = false;
    m.f.assign((size_t)N * m.Kp, 0.f);
#if NCXV_X86
    if (g_avx2 && (N % 16) == 0) {
        pack_bf16_avx2(w, N, K, m);
        return;
    }
#endif
    for (int n = 0; n < N; ++n) {
        const size_t nb = (size_t)(n / 16), j = (size_t)(n % 16);
        for (int k = 0; k < K; ++k) m.f[(nb * m.Kp + k) * 16 + j] = bf16_to_f(w[(size_t)n * K + k]);
    }
}

// ------------------------------------------------------------------------------------------------
// GEMM: 16-column panels, KC=256 k-blocks, MR x 16 register tiles
// ------------------------------------------------------------------------------------------------
static constexpr int KC = 256;

#if NCXV_X86
// Bit-exact AVX2 FWHT-128: performs the exact same IEEE-754 float butterfly pairs in stages 1, 2, 4, 8, 16, 32, 64.
NCXV_AVX2 static void fwht128_avx2(float* v) {
    const __m256 sign1 = _mm256_setr_ps(0.f, -0.f, 0.f, -0.f, 0.f, -0.f, 0.f, -0.f);
    const __m256 sign2 = _mm256_setr_ps(0.f, 0.f, -0.f, -0.f, 0.f, 0.f, -0.f, -0.f);
    const __m256 sign4 = _mm256_setr_ps(0.f, 0.f, 0.f, 0.f, -0.f, -0.f, -0.f, -0.f);
    __m256 r[16];
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(v + i * 8);
        // len = 1
        x = _mm256_add_ps(_mm256_moveldup_ps(x), _mm256_xor_ps(_mm256_movehdup_ps(x), sign1));
        // len = 2
        x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44), _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), sign2));
        // len = 4
        x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00), _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), sign4));
        r[i] = x;
    }
    // len = 8, 16, 32, 64
    for (int step = 1; step < 16; step <<= 1) {
        for (int i = 0; i < 16; i += 2 * step) {
            for (int j = i; j < i + step; ++j) {
                const __m256 a = r[j], b = r[j + step];
                r[j] = _mm256_add_ps(a, b);
                r[j + step] = _mm256_sub_ps(a, b);
            }
        }
    }
    const __m256 sc = _mm256_set1_ps(0.08838834764831845f);
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + i * 8, _mm256_mul_ps(r[i], sc));
}
#endif

static void fwht128(float* v) {
#if NCXV_X86
    if (g_avx2) {
        fwht128_avx2(v);
        return;
    }
#endif
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
    const float sc = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) v[i] *= sc;
}

template <int MR>
static void ukr_scalar(const float* X, size_t ldx, const float* wb, int kc, float* C, size_t ldc, bool acc) {
    float c[MR][16];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < 16; ++j) c[i][j] = acc ? C[i * ldc + j] : 0.f;
    for (int k = 0; k < kc; ++k)
        for (int i = 0; i < MR; ++i) {
            const float x = X[i * ldx + k];
            for (int j = 0; j < 16; ++j) c[i][j] += x * wb[k * 16 + j];
        }
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < 16; ++j) C[i * ldc + j] = c[i][j];
}

static void deq_scalar(const int8_t* q, const float* s, int k0, int kc, float* wb) {
    // q points at the panel start (k = 0), s at the panel's scale start
    for (int k = 0; k < kc; ++k) {
        const float* sg = s + (size_t)((k0 + k) >> 6) * 16;
        const int8_t* qk = q + (size_t)(k0 + k) * 16;
        for (int j = 0; j < 16; ++j) wb[k * 16 + j] = (float)qk[j] * sg[j];
    }
}

#if NCXV_X86
template <int MR>
NCXV_AVX2 static void ukr_avx2(const float* X, size_t ldx, const float* wb, int kc, float* C, size_t ldc, bool acc) {
    // 6 x 16 register tile with named accumulators (an __m256 array made GCC spill every accumulator each iteration)
    static_assert(MR == 6, "6-row kernel");
    __m256 a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5;
    if (acc) {
        a0 = _mm256_loadu_ps(C), b0 = _mm256_loadu_ps(C + 8);
        a1 = _mm256_loadu_ps(C + ldc), b1 = _mm256_loadu_ps(C + ldc + 8);
        a2 = _mm256_loadu_ps(C + 2 * ldc), b2 = _mm256_loadu_ps(C + 2 * ldc + 8);
        a3 = _mm256_loadu_ps(C + 3 * ldc), b3 = _mm256_loadu_ps(C + 3 * ldc + 8);
        a4 = _mm256_loadu_ps(C + 4 * ldc), b4 = _mm256_loadu_ps(C + 4 * ldc + 8);
        a5 = _mm256_loadu_ps(C + 5 * ldc), b5 = _mm256_loadu_ps(C + 5 * ldc + 8);
    } else {
        a0 = b0 = a1 = b1 = a2 = b2 = a3 = b3 = a4 = b4 = a5 = b5 = _mm256_setzero_ps();
    }
    const float *x0 = X, *x1 = X + ldx, *x2 = X + 2 * ldx, *x3 = X + 3 * ldx, *x4 = X + 4 * ldx, *x5 = X + 5 * ldx;
    for (int k = 0; k < kc; ++k) {
        const __m256 w0 = _mm256_loadu_ps(wb + k * 16), w1 = _mm256_loadu_ps(wb + k * 16 + 8);
        __m256 x;
        x = _mm256_broadcast_ss(x0 + k), a0 = _mm256_fmadd_ps(x, w0, a0), b0 = _mm256_fmadd_ps(x, w1, b0);
        x = _mm256_broadcast_ss(x1 + k), a1 = _mm256_fmadd_ps(x, w0, a1), b1 = _mm256_fmadd_ps(x, w1, b1);
        x = _mm256_broadcast_ss(x2 + k), a2 = _mm256_fmadd_ps(x, w0, a2), b2 = _mm256_fmadd_ps(x, w1, b2);
        x = _mm256_broadcast_ss(x3 + k), a3 = _mm256_fmadd_ps(x, w0, a3), b3 = _mm256_fmadd_ps(x, w1, b3);
        x = _mm256_broadcast_ss(x4 + k), a4 = _mm256_fmadd_ps(x, w0, a4), b4 = _mm256_fmadd_ps(x, w1, b4);
        x = _mm256_broadcast_ss(x5 + k), a5 = _mm256_fmadd_ps(x, w0, a5), b5 = _mm256_fmadd_ps(x, w1, b5);
    }
    _mm256_storeu_ps(C, a0), _mm256_storeu_ps(C + 8, b0);
    _mm256_storeu_ps(C + ldc, a1), _mm256_storeu_ps(C + ldc + 8, b1);
    _mm256_storeu_ps(C + 2 * ldc, a2), _mm256_storeu_ps(C + 2 * ldc + 8, b2);
    _mm256_storeu_ps(C + 3 * ldc, a3), _mm256_storeu_ps(C + 3 * ldc + 8, b3);
    _mm256_storeu_ps(C + 4 * ldc, a4), _mm256_storeu_ps(C + 4 * ldc + 8, b4);
    _mm256_storeu_ps(C + 5 * ldc, a5), _mm256_storeu_ps(C + 5 * ldc + 8, b5);
}
NCXV_AVX2 static void deq_avx2(const int8_t* q, const float* s, int k0, int kc, float* wb) {
    for (int k = 0; k < kc; ++k) {
        const float* sg = s + (size_t)((k0 + k) >> 6) * 16;
        const __m128i qq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + (size_t)(k0 + k) * 16));
        const __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qq));
        const __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qq, 8)));
        _mm256_storeu_ps(wb + k * 16, _mm256_mul_ps(lo, _mm256_loadu_ps(sg)));
        _mm256_storeu_ps(wb + k * 16 + 8, _mm256_mul_ps(hi, _mm256_loadu_ps(sg + 8)));
    }
}

// AVX-512: 12 rows x 1 or 2 panels (16 or 32 columns), named zmm accumulators.
// Internal linkage (anonymous namespace) so check_isa_guard recognizes the AVX-512 helper cleanly.
namespace {
#define NCXV_R12(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11)
template <int NPAN>
NCXV_AVX512 static void ukr512(const float* X, size_t ldx, const float* w0p, const float* w1p, int kc, float* C, size_t ldc, bool acc) {
#define NCXV_DECL(i) __m512 a##i, b##i; const float* x##i = X + (i) * ldx;
    NCXV_R12(NCXV_DECL)
#undef NCXV_DECL
    if (acc) {
#define NCXV_LD(i) a##i = _mm512_loadu_ps(C + (i) * ldc); b##i = NPAN == 2 ? _mm512_loadu_ps(C + (i) * ldc + 16) : _mm512_setzero_ps();
        NCXV_R12(NCXV_LD)
#undef NCXV_LD
    } else {
#define NCXV_Z(i) a##i = _mm512_setzero_ps(); b##i = _mm512_setzero_ps();
        NCXV_R12(NCXV_Z)
#undef NCXV_Z
    }
    for (int k = 0; k < kc; ++k) {
        const __m512 w0 = _mm512_loadu_ps(w0p + k * 16);
        const __m512 w1 = NPAN == 2 ? _mm512_loadu_ps(w1p + k * 16) : w0;
#define NCXV_FM(i)                                         \
    {                                                      \
        const __m512 x = _mm512_set1_ps(x##i[k]);          \
        a##i = _mm512_fmadd_ps(x, w0, a##i);               \
        if (NPAN == 2) b##i = _mm512_fmadd_ps(x, w1, b##i); \
    }
        NCXV_R12(NCXV_FM)
#undef NCXV_FM
    }
#define NCXV_ST(i) _mm512_storeu_ps(C + (i) * ldc, a##i); if (NPAN == 2) _mm512_storeu_ps(C + (i) * ldc + 16, b##i);
    NCXV_R12(NCXV_ST)
#undef NCXV_ST
}

// mr (1..12) rows x np (1 or 2) panels; remainder rows through zero-padded copies
static void ukr12(int mr, int np, const float* X, size_t ldx, const float* w0, const float* w1, int kc, float* C, size_t ldc, bool acc) {
    if (mr == 12) {
        if (np == 2) ukr512<2>(X, ldx, w0, w1, kc, C, ldc, acc);
        else ukr512<1>(X, ldx, w0, w0, kc, C, ldc, acc);
        return;
    }
    alignas(64) float xt[12 * KC];
    alignas(64) float ct[12 * 32];
    const int nc = 16 * np;
    for (int i = 0; i < 12; ++i) {
        for (int k = 0; k < kc; ++k) xt[i * KC + k] = i < mr ? X[i * ldx + k] : 0.f;
        for (int j = 0; j < nc; ++j) ct[i * 32 + j] = (i < mr && acc) ? C[i * ldc + j] : 0.f;
    }
    if (np == 2) ukr512<2>(xt, KC, w0, w1, kc, ct, 32, acc);
    else ukr512<1>(xt, KC, w0, w0, kc, ct, 32, acc);
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nc; ++j) C[i * ldc + j] = ct[i * 32 + j];
}
}  // namespace
#endif

static void ukr(int mr,const float* X, size_t ldx, const float* wb, int kc, float* C, size_t ldc, bool acc) {
#if NCXV_X86
    if (g_avx2) {
        if (mr == 6) {
            ukr_avx2<6>(X, ldx, wb, kc, C, ldc, acc);
            return;
        }
        // remainder rows: zero-padded 6-row copies of X and C
        alignas(32) float xt[6 * KC];
        alignas(32) float ct[6 * 16];
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < kc; ++k) xt[i * KC + k] = i < mr ? X[i * ldx + k] : 0.f;
            for (int j = 0; j < 16; ++j) ct[i * 16 + j] = (i < mr && acc) ? C[i * ldc + j] : 0.f;
        }
        ukr_avx2<6>(xt, KC, wb, kc, ct, 16, acc);
        for (int i = 0; i < mr; ++i)
            for (int j = 0; j < 16; ++j) C[i * ldc + j] = ct[i * 16 + j];
        return;
    }
#endif
    switch (mr) {
        case 6: ukr_scalar<6>(X, ldx, wb, kc, C, ldc, acc); return;
        case 5: ukr_scalar<5>(X, ldx, wb, kc, C, ldc, acc); return;
        case 4: ukr_scalar<4>(X, ldx, wb, kc, C, ldc, acc); return;
        case 3: ukr_scalar<3>(X, ldx, wb, kc, C, ldc, acc); return;
        case 2: ukr_scalar<2>(X, ldx, wb, kc, C, ldc, acc); return;
        default: ukr_scalar<1>(X, ldx, wb, kc, C, ldc, acc); return;
    }
}

void cpu_linear(Pool& pool, const CpuMat& W, const float* X, int M, size_t ldx, float* Y, std::vector<float>& xs) {
    const int K = W.K, Kp = W.Kp, N = W.N;
    const float* Xp = X;
    size_t ldp = ldx;
    if (W.fwht || Kp != K || ldx != (size_t)K) {
        xs.resize((size_t)M * Kp);
        pool.run(M, [&](int m, int) {
            float* d = xs.data() + (size_t)m * Kp;
            std::memcpy(d, X + (size_t)m * ldx, (size_t)K * 4);
            for (int k = K; k < Kp; ++k) d[k] = 0.f;
            if (W.fwht)
                for (int b = 0; b < K; b += 128) fwht128(d + b);
        });
        Xp = xs.data();
        ldp = (size_t)Kp;
    }
    // task = NP consecutive 16-column panels x one chunk of MB rows; per KC block the NP panels are dequantised once
    // and every 6-row X tile (in L1) is applied to all NP panels
    constexpr int NP = 4;
    const int npan = N / 16;
    const int ngrp = (npan + NP - 1) / NP;
    const int nth = pool.size();
#if NCXV_X86
    const bool z = g_avx512;
#else
    const bool z = false;
#endif
    const int MR = z ? 12 : 6;
    int mch = std::max(1, std::min((3 * nth + ngrp - 1) / ngrp, (M + MR - 1) / MR));
    int MB = ((M + mch - 1) / mch + MR - 1) / MR * MR;
    mch = (M + MB - 1) / MB;
    pool.run(ngrp * mch, [&](int task, int) {
        alignas(32) static thread_local float wbuf[NP][KC * 16];
        const int g = task / mch, mc = task % mch;
        const int p0 = g * NP, np = std::min(NP, npan - p0);
        const int mlo = mc * MB, mhi = std::min(M, mlo + MB);
        for (int k0 = 0; k0 < Kp; k0 += KC) {
            const int kc = std::min(KC, Kp - k0);
            const float* wb[NP];
            for (int j = 0; j < np; ++j) {
                const int nb = p0 + j;
                if (W.q8) {
                    const int8_t* qp = W.q.data() + (size_t)nb * Kp * 16;
                    const float* sp = W.s.data() + (size_t)nb * (Kp / 64) * 16;
#if NCXV_X86
                    if (g_avx2) deq_avx2(qp, sp, k0, kc, wbuf[j]);
                    else
#endif
                        deq_scalar(qp, sp, k0, kc, wbuf[j]);
                    wb[j] = wbuf[j];
                } else {
                    wb[j] = W.f.data() + ((size_t)nb * Kp + k0) * 16;
                }
            }
            for (int m0 = mlo; m0 < mhi; m0 += MR) {
                const int mr = std::min(MR, mhi - m0);
                const float* xt = Xp + (size_t)m0 * ldp + k0;
#if NCXV_X86
                if (z) {
                    for (int j = 0; j < np; j += 2) {
                        const int n2 = std::min(2, np - j);
                        ukr12(mr, n2, xt, ldp, wb[j], wb[j + n2 - 1], kc, Y + (size_t)m0 * N + (size_t)(p0 + j) * 16, (size_t)N, k0 > 0);
                    }
                    continue;
                }
#endif
                for (int j = 0; j < np; ++j)
                    ukr(mr, xt, ldp, wb[j], kc, Y + (size_t)m0 * N + (size_t)(p0 + j) * 16, (size_t)N, k0 > 0);
            }
        }
    });
}

// ------------------------------------------------------------------------------------------------
// small ops
// ------------------------------------------------------------------------------------------------
static inline float rnd(bool rb, float x) { return rb ? bf16r(x) : x; }

#if NCXV_X86
NCXV_AVX2 static inline __m256 bf16r_avx2(__m256 x) {
    __m256i u = _mm256_castps_si256(x);
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1)));
    u = _mm256_and_si256(_mm256_add_epi32(u, bias), _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm256_castsi256_ps(u);
}

// Accurate cleanroom IEEE-754 range-reduced degree-6 polynomial expf (< 2e-7 relative error).
// Operand order (x second) preserves NaN through x86 vmaxps/vminps.
NCXV_AVX2 static inline __m256 exp256_ps(__m256 x) {
    const __m256 x_lo = _mm256_set1_ps(-87.33654475f);
    const __m256 x_hi = _mm256_set1_ps(88.0f);
    const __m256 xc = _mm256_min_ps(x_hi, _mm256_max_ps(x_lo, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333338e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    const __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    return _mm256_andnot_ps(_mm256_cmp_ps(x, x_lo, _CMP_LT_OQ), res);
}

NCXV_AVX2 static void rmsnorm_row_avx2(const float* r, const float* w, int D, float eps, float* o, bool rb) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 7 < D; i += 8) {
        const __m256 v = _mm256_loadu_ps(r + i);
        const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        s0 = _mm256_fmadd_pd(d0, d0, s0);
        s1 = _mm256_fmadd_pd(d1, d1, s1);
    }
    s0 = _mm256_add_pd(s0, s1);
    __m128d sd = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    sd = _mm_add_sd(sd, _mm_unpackhi_pd(sd, sd));
    double ss = _mm_cvtsd_f64(sd);
    for (; i < D; ++i) ss += (double)r[i] * r[i];
    const float inv = 1.0f / std::sqrt((float)(ss / D) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    if (rb) {
        for (; i + 7 < D; i += 8)
            _mm256_storeu_ps(o + i, bf16r_avx2(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + i), vinv), _mm256_loadu_ps(w + i))));
    } else {
        for (; i + 7 < D; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + i), vinv), _mm256_loadu_ps(w + i)));
    }
    for (; i < D; ++i) o[i] = rnd(rb, r[i] * inv * w[i]);
}

NCXV_AVX2 static void round_row_avx2(float* r, int D) {
    int i = 0;
    for (; i + 7 < D; i += 8) _mm256_storeu_ps(r + i, bf16r_avx2(_mm256_loadu_ps(r + i)));
    for (; i < D; ++i) r[i] = bf16r(r[i]);
}

NCXV_AVX2 static void add_round_slice_avx2(float* dst, const float* src, size_t lo, size_t hi, bool rb) {
    size_t i = lo;
    if (rb) {
        for (; i + 7 < hi; i += 8) {
            const __m256 s = bf16r_avx2(_mm256_loadu_ps(src + i));
            _mm256_storeu_ps(dst + i, bf16r_avx2(_mm256_add_ps(_mm256_loadu_ps(dst + i), s)));
        }
    } else {
        for (; i + 7 < hi; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < hi; ++i) dst[i] = rnd(rb, dst[i] + rnd(rb, src[i]));
}

NCXV_AVX2 static void silu_mul_slice_avx2(float* a, const float* b, size_t lo, size_t hi, bool rb) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    size_t i = lo;
    if (rb) {
        for (; i + 7 < hi; i += 8) {
            const __m256 x1 = bf16r_avx2(_mm256_loadu_ps(a + i));
            const __m256 x3 = bf16r_avx2(_mm256_loadu_ps(b + i));
            const __m256 sl = bf16r_avx2(_mm256_div_ps(x1, _mm256_add_ps(one, exp256_ps(_mm256_xor_ps(x1, neg0)))));
            _mm256_storeu_ps(a + i, bf16r_avx2(_mm256_mul_ps(sl, x3)));
        }
    } else {
        for (; i + 7 < hi; i += 8) {
            const __m256 x1 = _mm256_loadu_ps(a + i);
            const __m256 x3 = _mm256_loadu_ps(b + i);
            const __m256 sl = _mm256_div_ps(x1, _mm256_add_ps(one, exp256_ps(_mm256_xor_ps(x1, neg0))));
            _mm256_storeu_ps(a + i, _mm256_mul_ps(sl, x3));
        }
    }
    for (; i < hi; ++i) {
        const float x1 = rnd(rb, a[i]), x3 = rnd(rb, b[i]);
        const float sl = rnd(rb, x1 / (1.0f + std::exp(-x1)));
        a[i] = rnd(rb, sl * x3);
    }
}
#endif

static void rmsnorm_rows(Pool& pool, const float* x, const float* w, int M, int D, float eps, float* y, bool rb) {
    pool.run(M, [&](int m, int) {
        const float* r = x + (size_t)m * D;
        float* o = y + (size_t)m * D;
#if NCXV_X86
        if (g_avx2) {
            rmsnorm_row_avx2(r, w, D, eps, o, rb);
            return;
        }
#endif
        double ss = 0;
        for (int i = 0; i < D; ++i) ss += (double)r[i] * r[i];
        const float inv = 1.0f / std::sqrt((float)(ss / D) + eps);
        for (int i = 0; i < D; ++i) o[i] = rnd(rb, r[i] * inv * w[i]);
    });
}

static void round_rows(Pool& pool, float* x, int M, int D, bool rb) {
    if (!rb) return;
    pool.run(M, [&](int m, int) {
        float* r = x + (size_t)m * D;
#if NCXV_X86
        if (g_avx2) {
            round_row_avx2(r, D);
            return;
        }
#endif
        for (int i = 0; i < D; ++i) r[i] = rnd(rb, r[i]);
    });
}

#if NCXV_X86
NCXV_AVX2 static float dot128_avx2(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    return _mm_cvtss_f32(h);
}
NCXV_AVX2 static void axpy128_avx2(float a, const float* x, float* y) {
    const __m256 av = _mm256_set1_ps(a);
    for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
}
#endif
static float dot128(const float* a, const float* b) {
#if NCXV_X86
    if (g_avx2) return dot128_avx2(a, b);
#endif
    float s = 0;
    for (int i = 0; i < 128; ++i) s += a[i] * b[i];
    return s;
}
static void axpy128(float a, const float* x, float* y) {
#if NCXV_X86
    if (g_avx2) {
        axpy128_avx2(a, x, y);
        return;
    }
#endif
    for (int i = 0; i < 128; ++i) y[i] += a * x[i];
}

// O[n, 2048] = softmax(Q K^T / sqrt(128)) V per head (16 heads x 128)
static void attention(Pool& pool, const float* Q, const float* K, const float* V, int n, float* O, bool rb) {
    const int QB = 4;
    const int nqb = (n + QB - 1) / QB;
    const float scale = 1.0f / std::sqrt(128.0f);
    pool.run(16 * nqb, [&](int task, int) {
        static thread_local std::vector<float> sc;
        sc.resize((size_t)n);
        const int h = task / nqb, qb = task % nqb;
        for (int i = qb * QB; i < std::min(n, qb * QB + QB); ++i) {
            const float* q = Q + (size_t)i * 2048 + h * 128;
            float mx = -INFINITY;
            for (int j = 0; j < n; ++j) {
                const float s = dot128(q, K + (size_t)j * 2048 + h * 128) * scale;
                sc[j] = s;
                mx = std::max(mx, s);
            }
            float l = 0;
            for (int j = 0; j < n; ++j) {
                sc[j] = std::exp(sc[j] - mx);
                l += sc[j];
            }
            alignas(32) float acc[128];
            for (int d = 0; d < 128; ++d) acc[d] = 0.f;
            for (int j = 0; j < n; ++j) axpy128(sc[j], V + (size_t)j * 2048 + h * 128, acc);
            float* o = O + (size_t)i * 2048 + h * 128;
            const float il = 1.0f / l;
            for (int d = 0; d < 128; ++d) o[d] = rnd(rb, acc[d] * il);
        }
    });
}

#if NCXV_X86
NCXV_AVX2 static void softmax_row_avx2(const float* s, float* p, int n, int nk, float scale) {
    const __m256 vsc = _mm256_set1_ps(scale);
    __m256 vmx = _mm256_set1_ps(-INFINITY);
    int j = 0;
    for (; j + 7 < n; j += 8) vmx = _mm256_max_ps(vmx, _mm256_mul_ps(_mm256_loadu_ps(s + j), vsc));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmx), _mm256_extractf128_ps(vmx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float mx = _mm_cvtss_f32(m4);
    for (; j < n; ++j) mx = std::max(mx, s[j] * scale);
    const __m256 vmx_b = _mm256_set1_ps(mx);
    __m256d sum0 = _mm256_setzero_pd(), sum1 = _mm256_setzero_pd();
    j = 0;
    for (; j + 7 < n; j += 8) {
        const __m256 e = exp256_ps(_mm256_fmsub_ps(_mm256_loadu_ps(s + j), vsc, vmx_b));
        _mm256_storeu_ps(p + j, e);
        sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
    }
    sum0 = _mm256_add_pd(sum0, sum1);
    __m128d sd = _mm_add_pd(_mm256_castpd256_pd128(sum0), _mm256_extractf128_pd(sum0, 1));
    sd = _mm_add_sd(sd, _mm_unpackhi_pd(sd, sd));
    double l = _mm_cvtsd_f64(sd);
    for (; j < n; ++j) {
        p[j] = std::exp(s[j] * scale - mx);
        l += p[j];
    }
    const float il = (float)(1.0 / l);
    const __m256 vil = _mm256_set1_ps(il);
    j = 0;
    for (; j + 7 < n; j += 8) _mm256_storeu_ps(p + j, _mm256_mul_ps(_mm256_loadu_ps(p + j), vil));
    for (; j < n; ++j) p[j] *= il;
    for (int k = n; k < nk; ++k) p[k] = 0.f;
}
#endif

// Pack K and V once per head. All 16 heads run in parallel across the thread pool, eliminating per-head barriers.
void attention_gemm(Pool& pool, const float* Q, const float* K, const float* V, int n, float* O, bool rb,
                    std::vector<float>& S, std::vector<float>& Pm, std::vector<float>& Oh, std::vector<float>& xs) {
    (void)xs;
    const int n16 = (n + 15) / 16 * 16, nk = (n + 63) / 64 * 64;
    const float scale = 1.0f / std::sqrt(128.0f);
    const int rows = std::min(n, 64);  // per-thread tile size
    // Keep caller-visible S/Pm/Oh sized conservatively (matching the memory-cap invariant tested by --attention-test).
    S.resize((size_t)rows * n16);
    Pm.resize((size_t)rows * nk);
    Oh.resize((size_t)rows * 128);
    pool.run(16, [&](int h, int) {
        static thread_local std::vector<float> Kh_f, Vt_f, s_buf, p_buf, o_buf;
        Kh_f.assign((size_t)n16 * 128, 0.f);
        Vt_f.assign((size_t)128 * nk, 0.f);
        s_buf.resize((size_t)rows * n16);
        p_buf.resize((size_t)rows * nk);
        o_buf.resize((size_t)rows * 128);
        for (int j = 0; j < n; ++j) {
            const float* kr = K + (size_t)j * 2048 + h * 128;
            const float* vr = V + (size_t)j * 2048 + h * 128;
            float* kd = Kh_f.data() + ((size_t)(j / 16) * 128) * 16 + (j % 16);
            for (int d = 0; d < 128; ++d) kd[(size_t)d * 16] = kr[d];
            for (int d = 0; d < 128; ++d) Vt_f[((size_t)(d / 16) * nk + j) * 16 + (d % 16)] = vr[d];
        }
        const int npan_s = n16 / 16;
        const int npan_v = 128 / 16;
#if NCXV_X86
        const bool z = g_avx512;
#else
        const bool z = false;
#endif
        const int MR = z ? 12 : 6;
        for (int first = 0; first < n; first += rows) {
            const int count = std::min(rows, n - first);
            const float* Qh = Q + (size_t)first * 2048 + h * 128;
            // S[count, n16] = Qh[count, 128] * Kh^T
            for (int m0 = 0; m0 < count; m0 += MR) {
                const int mr = std::min(MR, count - m0);
                const float* qt = Qh + (size_t)m0 * 2048;
#if NCXV_X86
                if (z) {
                    for (int p = 0; p < npan_s; p += 2) {
                        const int n2 = std::min(2, npan_s - p);
                        ukr12(mr, n2, qt, 2048, Kh_f.data() + (size_t)p * 128 * 16,
                              Kh_f.data() + (size_t)(p + n2 - 1) * 128 * 16, 128,
                              s_buf.data() + (size_t)m0 * n16 + (size_t)p * 16, (size_t)n16, false);
                    }
                    continue;
                }
#endif
                for (int p = 0; p < npan_s; ++p)
                    ukr(mr, qt, 2048, Kh_f.data() + (size_t)p * 128 * 16, 128,
                        s_buf.data() + (size_t)m0 * n16 + (size_t)p * 16, (size_t)n16, false);
            }
            // Softmax rows
            for (int i = 0; i < count; ++i) {
                const float* s = s_buf.data() + (size_t)i * n16;
                float* p = p_buf.data() + (size_t)i * nk;
#if NCXV_X86
                if (g_avx2) {
                    softmax_row_avx2(s, p, n, nk, scale);
                    continue;
                }
#endif
                float mx = -INFINITY;
                for (int j = 0; j < n; ++j) mx = std::max(mx, s[j] * scale);
                double l = 0;
                for (int j = 0; j < n; ++j) {
                    p[j] = std::exp(s[j] * scale - mx);
                    l += p[j];
                }
                const float il = (float)(1.0 / l);
                for (int j = 0; j < n; ++j) p[j] *= il;
                for (int j = n; j < nk; ++j) p[j] = 0.f;
            }
            // Oh[count, 128] = Pm[count, nk] * Vt^T
            for (int k0 = 0; k0 < nk; k0 += KC) {
                const int kc = std::min(KC, nk - k0);
                for (int m0 = 0; m0 < count; m0 += MR) {
                    const int mr = std::min(MR, count - m0);
                    const float* pt = p_buf.data() + (size_t)m0 * nk + k0;
#if NCXV_X86
                    if (z) {
                        for (int p = 0; p < npan_v; p += 2) {
                            const int n2 = std::min(2, npan_v - p);
                            ukr12(mr, n2, pt, (size_t)nk, Vt_f.data() + ((size_t)p * nk + k0) * 16,
                                  Vt_f.data() + ((size_t)(p + n2 - 1) * nk + k0) * 16, kc,
                                  o_buf.data() + (size_t)m0 * 128 + (size_t)p * 16, 128, k0 > 0);
                        }
                        continue;
                    }
#endif
                    for (int p = 0; p < npan_v; ++p)
                        ukr(mr, pt, (size_t)nk, Vt_f.data() + ((size_t)p * nk + k0) * 16, kc,
                            o_buf.data() + (size_t)m0 * 128 + (size_t)p * 16, 128, k0 > 0);
                }
            }
            for (int i = 0; i < count; ++i) {
                float* o = O + (size_t)(first + i) * 2048 + h * 128;
                const float* r = o_buf.data() + (size_t)i * 128;
                for (int d = 0; d < 128; ++d) o[d] = rnd(rb, r[d]);
            }
        }
    });
}

// ------------------------------------------------------------------------------------------------
// CpuVision
// ------------------------------------------------------------------------------------------------
static const ncx::Tensor* need(const ncx::Pack& pk, const std::string& name, int code, std::string& err) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) {
        if (err.empty()) err = "vision pack: missing tensor " + name;
        return nullptr;
    }
    if (code >= 0 && t->code != code) {
        if (err.empty()) err = "vision pack: " + name + " has format " + t->fmt;
        return nullptr;
    }
    return t;
}

int cpu_vision_threads(int requested, const char* limit, unsigned hardware, bool cap_70) {
    if (requested > 0) return requested;
    const int available = (int)std::max(1u, hardware);
    if (!limit) return cap_70 ? std::max(1, (available * 7) / 10) : available;
    const char* end = limit + std::strlen(limit);
    int n = 0;
    const auto result = std::from_chars(limit, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n <= 0) return 0;
    return std::min(n, available);
}

bool CpuVision::load(const ncx::Pack& pk, std::string& err) {
    const char* limit = std::getenv("NCXV_THREADS");
    const int nth = cpu_vision_threads(threads, limit, std::thread::hardware_concurrency(), cap_70_default);
    if (!nth) {
        err = "NCXV_THREADS must be a positive integer";
        return false;
    }
    pool.reset(new Pool(nth));
    if ((limit || cap_70_default) && threads <= 0)
        std::fprintf(stderr, "[ncx] CPU vision: %d threads including caller%s\n", pool->size(),
                     (!limit && cap_70_default) ? " (70% auto cap)" : "");
    if (const char* e = std::getenv("NCXV_ATTN_GEMM_MIN")) attn_gemm_min_n = std::atoi(e);
    auto f32 = [&](const std::string& name, std::vector<float>& v) {
        const ncx::Tensor* t = need(pk, name, ncx::C_F32, err);
        if (!t) return;
        v.resize((size_t)t->numel());
        std::memcpy(v.data(), pk.ptr(*t), v.size() * 4);
    };
    struct Job {
        const ncx::Tensor* t;
        CpuMat* m;
        int N, K;
    };
    std::vector<Job> jobs;
    auto mat = [&](const std::string& name, CpuMat& m) {
        const ncx::Tensor* t = need(pk, name, -1, err);
        if (!t) return;
        if (t->code != ncx::C_S8_K && t->code != ncx::C_BF16) {
            if (err.empty()) err = "vision pack: " + name + " has unsupported format " + t->fmt;
            return;
        }
        const int N = (int)t->shape[0];
        const int K = (int)(t->numel() / N);
        if (N % 16 || (t->code == ncx::C_S8_K && K % 256)) {
            if (err.empty()) err = "vision pack: " + name + " has an unsupported shape";
            return;
        }
        jobs.push_back({t, &m, N, K});
    };
    mat("vision_encoder.patch_conv.weight", patch);
    f32("vision_encoder.ln_pre.weight", ln_pre);
    layers.resize(30);
    for (int l = 0; l < 30; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        Layer& L = layers[(size_t)l];
        f32(p + "attention_norm.weight", L.attn_norm);
        f32(p + "ffn_norm.weight", L.ffn_norm);
        mat(p + "attention.wq.weight", L.wq);
        mat(p + "attention.wk.weight", L.wk);
        mat(p + "attention.wv.weight", L.wv);
        mat(p + "attention.wo.weight", L.wo);
        mat(p + "feed_forward.w1.weight", L.w1);
        mat(p + "feed_forward.w2.weight", L.w2);
        mat(p + "feed_forward.w3.weight", L.w3);
    }
    f32("pre_mm_projector_norm.weight", pre_mm);
    mat("patch_merger.merging_layer.weight", merger);
    mat("vision_language_adapter.w_in.weight", w_in);
    mat("vision_language_adapter.w_out.weight", w_out);
    if (!err.empty()) return false;
    pool->run((int)jobs.size(), [&](int i, int) {
        const Job& j = jobs[(size_t)i];
        const uint8_t* src = pk.ptr(*j.t);
        if (j.t->code == ncx::C_S8_K) pack_s8k(src, j.N, j.K, j.t->fwht, *j.m);
        else pack_bf16(reinterpret_cast<const uint16_t*>(src), j.N, j.K, *j.m);
    });
    return true;
}

size_t CpuVision::ram_bytes() const {
    size_t b = patch.bytes() + merger.bytes() + w_in.bytes() + w_out.bytes() + (ln_pre.size() + pre_mm.size()) * 4;
    for (auto& L : layers)
        b += L.wq.bytes() + L.wk.bytes() + L.wv.bytes() + L.wo.bytes() + L.w1.bytes() + L.w2.bytes() + L.w3.bytes() +
             (L.attn_norm.size() + L.ffn_norm.size()) * 4;
    return b + scratch_bytes;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool CpuVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err,
                       const std::function<bool()>& cancel_fn) {
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28";
        return false;
    }
    if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
    Pool& P = *pool;
    const double t0 = now_ms();
    const int hp = h / 14, wp = w / 14, n = hp * wp;
    const int D = 2048, FF = 6144;
    const float eps = 1e-5f;
    const bool rb = round_bf16;
    std::vector<float> xs;            // linear input scratch
    std::vector<float> at_s, at_p, at_o;  // GEMM attention scratch
    // ---- patch conv as a GEMM: patches [n, 588] (pixels rounded to bf16 like img.to(bf16)), c-major then ky, kx
    std::vector<float> pt((size_t)n * 588);
    P.run(n, [&](int p, int) {
        const int py = p / wp, px = p % wp;
        float* d = pt.data() + (size_t)p * 588;
        for (int c = 0; c < 3; ++c)
            for (int ky = 0; ky < 14; ++ky)
                for (int kx = 0; kx < 14; ++kx)
                    d[c * 196 + ky * 14 + kx] = rnd(rb, chw[((size_t)c * h + (size_t)(py * 14 + ky)) * w + (size_t)(px * 14 + kx)]);
    });
    std::vector<float> hid((size_t)n * D), xn((size_t)n * D), q((size_t)n * D), k((size_t)n * D), v((size_t)n * D),
        ao((size_t)n * D), a((size_t)n * FF), b((size_t)n * FF);
    cpu_linear(P, patch, pt.data(), n, 588, a.data(), xs);  // a used as [n, 2048] scratch
    round_rows(P, a.data(), n, D, rb);
    rmsnorm_rows(P, a.data(), ln_pre.data(), n, D, eps, hid.data(), rb);
    // ---- 2D RoPE tables: pair i < 32 -> row * theta^(-4i/128), i >= 32 -> col * theta^(-(4(i-32)+2)/128)
    std::vector<float> rc((size_t)n * 64), rs((size_t)n * 64);
    {
        float fr[64];
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
        for (int p = 0; p < n; ++p) {
            const float gy = (float)(p / wp), gx = (float)(p % wp);
            for (int i = 0; i < 64; ++i) {
                const float ang = i < 32 ? gy * fr[2 * i] : gx * fr[2 * (i - 32) + 1];
                rc[(size_t)p * 64 + i] = std::cos(ang);
                rs[(size_t)p * 64 + i] = std::sin(ang);
            }
        }
    }
    auto rope = [&](float* t) {
        P.run(n, [&](int p, int) {
            float* r = t + (size_t)p * D;
            const float* c = rc.data() + (size_t)p * 64;
            const float* s = rs.data() + (size_t)p * 64;
            for (int hh = 0; hh < 16; ++hh)
                for (int i = 0; i < 64; ++i) {
                    float* e = r + hh * 128 + 2 * i;
                    const float t0v = e[0], t1v = e[1];
                    e[0] = rnd(rb, t0v * c[i] - t1v * s[i]);
                    e[1] = rnd(rb, t0v * s[i] + t1v * c[i]);
                }
        });
    };
    auto add_round = [&](float* dst, const float* src, size_t cnt) {
        const int chunks = 256;
        P.run(chunks, [&](int ci, int) {
            const size_t lo = cnt * (size_t)ci / chunks, hi = cnt * (size_t)(ci + 1) / chunks;
#if NCXV_X86
            if (g_avx2) {
                add_round_slice_avx2(dst, src, lo, hi, rb);
                return;
            }
#endif
            for (size_t i = lo; i < hi; ++i) dst[i] = rnd(rb, dst[i] + rnd(rb, src[i]));
        });
    };
    const double t1 = now_ms();
    for (const Layer& L : layers) {
        if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
        rmsnorm_rows(P, hid.data(), L.attn_norm.data(), n, D, eps, xn.data(), rb);
        cpu_linear(P, L.wq, xn.data(), n, D, q.data(), xs);
        cpu_linear(P, L.wk, xn.data(), n, D, k.data(), xs);
        cpu_linear(P, L.wv, xn.data(), n, D, v.data(), xs);
        round_rows(P, q.data(), n, D, rb);
        round_rows(P, k.data(), n, D, rb);
        round_rows(P, v.data(), n, D, rb);
        rope(q.data());
        rope(k.data());
        if (n >= attn_gemm_min_n) attention_gemm(P, q.data(), k.data(), v.data(), n, ao.data(), rb, at_s, at_p, at_o, xs);
        else attention(P, q.data(), k.data(), v.data(), n, ao.data(), rb);
        cpu_linear(P, L.wo, ao.data(), n, D, q.data(), xs);
        add_round(hid.data(), q.data(), (size_t)n * D);
        rmsnorm_rows(P, hid.data(), L.ffn_norm.data(), n, D, eps, xn.data(), rb);
        cpu_linear(P, L.w1, xn.data(), n, D, a.data(), xs);
        cpu_linear(P, L.w3, xn.data(), n, D, b.data(), xs);
        {
            const size_t cnt = (size_t)n * FF;
            const int chunks = 256;
            P.run(chunks, [&](int ci, int) {
                const size_t lo = cnt * (size_t)ci / chunks, hi = cnt * (size_t)(ci + 1) / chunks;
#if NCXV_X86
                if (g_avx2) {
                    silu_mul_slice_avx2(a.data(), b.data(), lo, hi, rb);
                    return;
                }
#endif
                for (size_t i = lo; i < hi; ++i) {
                    const float x1 = rnd(rb, a[i]), x3 = rnd(rb, b[i]);
                    const float sl = rnd(rb, x1 / (1.0f + std::exp(-x1)));
                    a[i] = rnd(rb, sl * x3);
                }
            });
        }
        cpu_linear(P, L.w2, a.data(), n, FF, q.data(), xs);
        add_round(hid.data(), q.data(), (size_t)n * D);
    }
    const double t2 = now_ms();
    if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
    // ---- pre_mm norm, 2x2 unfold (channel-major: c*4 + ky*2 + kx), merger, adapter
    rmsnorm_rows(P, hid.data(), pre_mm.data(), n, D, eps, xn.data(), rb);
    const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
    std::vector<float> unf((size_t)nt * 4 * D);
    P.run(nt, [&](int l, int) {
        const int i = l / gw, j = l % gw;
        float* d = unf.data() + (size_t)l * 4 * D;
        for (int ky = 0; ky < 2; ++ky)
            for (int kx = 0; kx < 2; ++kx) {
                const float* s = xn.data() + (size_t)((2 * i + ky) * wp + 2 * j + kx) * D;
                for (int c = 0; c < D; ++c) d[c * 4 + ky * 2 + kx] = s[c];
            }
    });
    std::vector<float> mg((size_t)nt * D), ai((size_t)nt * 3072), yo((size_t)nt * 3072);
    cpu_linear(P, merger, unf.data(), nt, (size_t)4 * D, mg.data(), xs);
    round_rows(P, mg.data(), nt, D, rb);
    cpu_linear(P, w_in, mg.data(), nt, D, ai.data(), xs);
    for (size_t i = 0; i < ai.size(); ++i) {
        const float x = rnd(rb, ai[i]);
        const float g = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        ai[i] = rnd(rb, g);
    }
    cpu_linear(P, w_out, ai.data(), nt, 3072, yo.data(), xs);
    out.resize(yo.size());
    for (size_t i = 0; i < yo.size(); ++i) out[i] = f_to_bf16(yo[i]);
    const double t3 = now_ms();
    scratch_bytes = (pt.size() + hid.size() * 6 + a.size() * 2 + rc.size() * 2 + unf.size() + mg.size() + ai.size() * 2 +
                     xs.capacity() + at_s.capacity() + at_p.capacity() + at_o.capacity()) * 4;
    ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
    return true;
}

}  // namespace ncxv

const char* ncx_vision_cpu_isa() {
#if NCXV_X86
    if (ncxv::g_avx512) return "avx512";
    if (ncxv::g_avx2) return "avx2";
#endif
    return "scalar";
}
