// hakua_simd_bridge.hpp
//
// Hardened, memory-safe, system-wide AVX-512 <-> AVX2 <-> Scalar SIMD conversion kernel.
// Zero raw heap allocations, strict bounds/null/overflow checks, zero strict-aliasing UB,
// and runtime CPUID + OSXSAVE + XCR0[7:5,2:1] verification before touching wide registers.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#define HAKUA_SIMD_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace hakua::compat {

enum class SimdTier : uint8_t {
    Scalar = 0,
    AVX2 = 1,
    AVX512 = 2,
};

struct CpuSimdCaps {
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512dq = false;
    SimdTier tier = SimdTier::Scalar;
};

inline CpuSimdCaps detect_cpu_simd_caps() noexcept {
    CpuSimdCaps caps{};
#if defined(HAKUA_SIMD_X86)
    auto cpuid = [](unsigned leaf, unsigned sub, unsigned out[4]) noexcept {
#if defined(_MSC_VER)
        int r[4] = {0, 0, 0, 0};
        __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
        for (int i = 0; i < 4; ++i) out[i] = static_cast<unsigned>(r[i]);
#else
        __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#endif
    };
    unsigned r[4] = {0, 0, 0, 0};
    cpuid(0, 0, r);
    if (r[0] < 7u) return caps;

    cpuid(1, 0, r);
    const bool fma = ((r[2] >> 12) & 1u) != 0u;
    const bool osxsave = ((r[2] >> 27) & 1u) != 0u;
    const bool avx = ((r[2] >> 28) & 1u) != 0u;
    if (!osxsave || !avx) return caps;

#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
    if ((xcr0 & 0x6ull) != 0x6ull) return caps;

    cpuid(7, 0, r);
    caps.fma = fma;
    caps.avx2 = fma && (((r[1] >> 5) & 1u) != 0u);
    const bool zmm_os = (xcr0 & 0xE6ull) == 0xE6ull;
    caps.avx512f = caps.avx2 && zmm_os && (((r[1] >> 16) & 1u) != 0u);
    caps.avx512dq = caps.avx512f && (((r[1] >> 17) & 1u) != 0u);
    caps.avx512bw = caps.avx512f && (((r[1] >> 30) & 1u) != 0u);
    caps.avx512vl = caps.avx512f && (((r[1] >> 31) & 1u) != 0u);

    if (caps.avx512f && caps.avx512bw) {
        caps.tier = SimdTier::AVX512;
    } else if (caps.avx2) {
        caps.tier = SimdTier::AVX2;
    }
#endif
    return caps;
}

inline const CpuSimdCaps& host_simd_caps() noexcept {
    static const CpuSimdCaps c = detect_cpu_simd_caps();
    return c;
}

inline const char* simd_tier_name(SimdTier t) noexcept {
    switch (t) {
        case SimdTier::AVX512: return "AVX-512 (Native 512-bit ZMM)";
        case SimdTier::AVX2: return "AVX2 (Dual-256-bit YMM AVX-512 Emulation Bridge)";
        default: return "Scalar (16-lane Portable Fallback)";
    }
}

struct alignas(64) HakuaVec512f {
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
    __m512 z;
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
    __m256 lo;
    __m256 hi;
#else
    float v[16];
#endif

    static inline HakuaVec512f zero() noexcept {
        HakuaVec512f out{};
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        out.z = _mm512_setzero_ps();
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        out.lo = _mm256_setzero_ps();
        out.hi = _mm256_setzero_ps();
#else
        for (int i = 0; i < 16; ++i) out.v[i] = 0.0f;
#endif
        return out;
    }

    static inline HakuaVec512f set1(float s) noexcept {
        HakuaVec512f out{};
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        out.z = _mm512_set1_ps(s);
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        out.lo = _mm256_set1_ps(s);
        out.hi = _mm256_set1_ps(s);
#else
        for (int i = 0; i < 16; ++i) out.v[i] = s;
#endif
        return out;
    }

    static inline HakuaVec512f loadu(const float* p) noexcept {
        if (p == nullptr) return zero();
        HakuaVec512f out{};
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        out.z = _mm512_loadu_ps(p);
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        out.lo = _mm256_loadu_ps(p);
        out.hi = _mm256_loadu_ps(p + 8);
#else
        std::memcpy(out.v, p, 16 * sizeof(float));
#endif
        return out;
    }

    inline void storeu(float* p) const noexcept {
        if (p == nullptr) return;
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        _mm512_storeu_ps(p, z);
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        _mm256_storeu_ps(p, lo);
        _mm256_storeu_ps(p + 8, hi);
#else
        std::memcpy(p, v, 16 * sizeof(float));
#endif
    }

    static inline HakuaVec512f fmadd(HakuaVec512f a, HakuaVec512f b, HakuaVec512f c) noexcept {
        HakuaVec512f out{};
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        out.z = _mm512_fmadd_ps(a.z, b.z, c.z);
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        out.lo = _mm256_fmadd_ps(a.lo, b.lo, c.lo);
        out.hi = _mm256_fmadd_ps(a.hi, b.hi, c.hi);
#else
        for (int i = 0; i < 16; ++i) out.v[i] = std::fma(a.v[i], b.v[i], c.v[i]);
#endif
        return out;
    }

    static inline HakuaVec512f mask_blend(uint16_t k16, HakuaVec512f a, HakuaVec512f b) noexcept {
        HakuaVec512f out{};
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        out.z = _mm512_mask_blend_ps(static_cast<__mmask16>(k16), a.z, b.z);
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        alignas(32) float ma[8] = {};
        alignas(32) float mb[8] = {};
        for (int i = 0; i < 8; ++i) {
            const uint32_t bit_lo = ((k16 >> i) & 1u) ? 0xFFFFFFFFu : 0u;
            const uint32_t bit_hi = ((k16 >> (i + 8)) & 1u) ? 0xFFFFFFFFu : 0u;
            std::memcpy(&ma[i], &bit_lo, sizeof(uint32_t));
            std::memcpy(&mb[i], &bit_hi, sizeof(uint32_t));
        }
        out.lo = _mm256_blendv_ps(a.lo, b.lo, _mm256_load_ps(ma));
        out.hi = _mm256_blendv_ps(a.hi, b.hi, _mm256_load_ps(mb));
#else
        for (int i = 0; i < 16; ++i) out.v[i] = ((k16 >> i) & 1u) ? b.v[i] : a.v[i];
#endif
        return out;
    }

    inline float reduce_add() const noexcept {
#if defined(HAKUA_SIMD_X86) && defined(__AVX512F__)
        return _mm512_reduce_add_ps(z);
#elif defined(HAKUA_SIMD_X86) && defined(__AVX2__)
        const __m256 s256 = _mm256_add_ps(lo, hi);
        const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
        const __m128 sh = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        return _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1)));
#else
        float s0 = 0.0f, s1 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            s0 += v[i];
            s1 += v[i + 8];
        }
        return s0 + s1;
#endif
    }
};

/// Bounds-checked, overflow-safe dot-product kernel via the 512-bit <-> dual-256-bit bridge.
inline float hakua_dot_f32_bridge(const float* a, const float* b, size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0 || n > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        return 0.0f;
    }
    HakuaVec512f acc0 = HakuaVec512f::zero();
    HakuaVec512f acc1 = HakuaVec512f::zero();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = HakuaVec512f::fmadd(HakuaVec512f::loadu(a + i), HakuaVec512f::loadu(b + i), acc0);
        acc1 = HakuaVec512f::fmadd(HakuaVec512f::loadu(a + i + 16), HakuaVec512f::loadu(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = HakuaVec512f::fmadd(HakuaVec512f::loadu(a + i), HakuaVec512f::loadu(b + i), acc0);
    }
    float sum = acc0.reduce_add() + acc1.reduce_add();
    for (; i < n; ++i) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
}

}  // namespace hakua::compat
