// src/q4lite/q4_moe_cpu.cpp - see q4_moe_cpu.hpp.  Build this file WITHOUT floating-point contraction beyond the explicit fmaf calls (the CMake does: -ffp-contract=off, /fp:precise).
#include "q4_moe_cpu.hpp"
#include "q4_moe_cpu_rdna23.hpp"
#include "q4_moe_cpu_rdna23_kern.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define Q4_SPECMOEOFF_HAVE_AVX2_TARGET 1
#else
#define Q4_SPECMOEOFF_HAVE_AVX2_TARGET 0
#endif

// cl.exe / clang-cl / icx have no target attribute: there the AVX2 kernels are q4_moe_cpu_avx2.cpp's (/arch:AVX2), in builds that compile it
#if !Q4_SPECMOEOFF_HAVE_AVX2_TARGET && defined(Q4LITE_HAVE_SPEC_AVX2_TU) && defined(_MSC_VER) && defined(_M_X64)
#include "q4_moe_cpu_avx2_kern.hpp"
#define Q4_SPECMOEOFF_HAVE_AVX2_TU 1
#else
#define Q4_SPECMOEOFF_HAVE_AVX2_TU 0
#endif
#define Q4_SPECMOEOFF_HAVE_AVX2 (Q4_SPECMOEOFF_HAVE_AVX2_TARGET || Q4_SPECMOEOFF_HAVE_AVX2_TU)

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <immintrin.h>
#endif
#define Q4_SPECMOEOFF_X86 1
#else
#define Q4_SPECMOEOFF_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define Q4_SPECMOEOFF_NEON 1
#else
#define Q4_SPECMOEOFF_NEON 0
#endif

#if defined(Q4LITE_HAVE_RDNA23_AVX512) && (defined(__x86_64__) || defined(_M_X64))   // (rdna23_avx512_supported reads cpuid on MSVC-style compilers)
#define Q4_SPECMOEOFF_HAVE_AVX512 1
#else
#define Q4_SPECMOEOFF_HAVE_AVX512 0
#endif

namespace strata::q4lite::cpu {

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            exp = 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

const uint8_t* e8p_table() {
    static const std::vector<uint8_t> t = [] {
        std::vector<uint8_t> v(2048);
        build_e8p_codebook(v.data());
        return v;
    }();
    return t.data();
}

void sb_decode_raw(int code, const uint8_t* blk, int32_t q[256], float eff[4], const uint8_t* e8p) {
    const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
    for (int g = 0; g < 4; ++g) eff[g] = D * (static_cast<float>(blk[2 + g]) / 255.0f);
    const uint8_t* pl = blk + 6;
    switch (code) {
    case 1:
        for (int i = 0; i < 256; ++i) {
            int b = pl[i / 5];
            for (int k = i % 5; k > 0; --k) b /= 3;
            q[i] = (b % 3) - 1;
        }
        break;
    case 2:
        for (int i = 0; i < 256; ++i) q[i] = (pl[i >> 2] >> (2 * (i & 3))) & 3;
        break;
    case 3:
        for (int i = 0; i < 256; ++i) q[i] = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
        break;
    case 4:
        for (int i = 0; i < 256; ++i) q[i] = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
        break;
    case 5:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
        break;
    case 6:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
        break;
    case 7: {
        const uint8_t* tab = e8p ? e8p : e8p_table();
        for (int l = 0; l < 32; ++l) {
            const int idx = pl[2 * l], sg = pl[2 * l + 1];
            for (int j = 0; j < 8; ++j) {
                const int m = tab[idx * 8 + j];
                q[8 * l + j] = ((sg >> j) & 1) ? -m : m;
            }
        }
        break;
    }
    case 8:
        for (int i = 0; i < 256; ++i) q[i] = static_cast<int8_t>(pl[i]);
        break;
    default:
        for (int i = 0; i < 256; ++i) q[i] = 0;
        break;
    }
}

void decode_row(int code, const uint8_t* row, int K, float* w, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    for (int sb = 0; sb < K / 256; ++sb) {
        int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        for (int i = 0; i < 256; ++i) w[sb * 256 + i] = (static_cast<float>(q[i]) - sk_half(code)) * eff[i >> 6];
    }
}

float dot_row(int code, const uint8_t* row, int K, const float* x, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    float lane[32];
    for (int l = 0; l < 32; ++l) lane[l] = 0.0f;
    for (int sb = 0; sb < K / 256; ++sb) {
        int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        for (int l = 0; l < 32; ++l) {
            float s = 0.0f;
            for (int j = 0; j < 8; ++j) s = std::fmaf(static_cast<float>(q[8 * l + j]) - half, x[sb * 256 + 8 * l + j], s);
            lane[l] = std::fmaf(eff[l >> 3], s, lane[l]);
        }
    }
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
    return lane[0];
}

float dot_row_q8(int code, const uint8_t* row, int K, const Q8Block* xq, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    const bool sgn = code_signed(code);
    float lane[32];
    for (int l = 0; l < 32; ++l) lane[l] = 0.0f;
    for (int sb = 0; sb < K / 256; ++sb) {
        int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 3;
            const Q8Block& xb = xq[sb * 4 + g];
            int32_t isum = 0;
            for (int j = 0; j < 8; ++j) isum += q[8 * l + j] * static_cast<int32_t>(xb.qs[(l & 7) * 8 + j]);
            if (sgn) {
                lane[l] = std::fmaf(eff[g] * xb.d, static_cast<float>(isum), lane[l]);
            } else {
                const float t = std::fmaf(xb.d, static_cast<float>(isum), -((half * 0.125f) * xb.s));
                lane[l] = std::fmaf(eff[g], t, lane[l]);
            }
        }
    }
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
    return lane[0];
}

void quant_q8(const float* x, Q8Block* out, int K) {
    for (int b = 0; b < K / 64; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(x[b * 64 + i]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int qsum = 0;
        for (int i = 0; i < 64; ++i) {
            int q = static_cast<int>(std::nearbyint(x[b * 64 + i] * inv));
            q = std::max(-127, std::min(127, q));
            out[b].qs[i] = static_cast<int8_t>(q);
            qsum += q;
        }
        out[b].d = d;
        out[b].s = d * static_cast<float>(qsum);
    }
}

void fwht128(const float* x, float* y, int K) {
    for (int b = 0; b < K / 128; ++b) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = x[b * 128 + i];
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (int i = 0; i < 128; ++i) y[b * 128 + i] = v[i] * kNorm128;
    }
}

void expert_gu(const ExpertSlab& e, int D, int I, const float* x_rot, bool q8, float* gu, const uint8_t* e8p) {
    const int sbb = sb_bytes(e.gu_code);
    const uint8_t* W = e.body + 2 * I;
    std::vector<Q8Block> xq;
    if (q8) {
        xq.resize(D / 64);
        quant_q8(x_rot, xq.data(), D);
    }
    for (int r = 0; r < 2 * I; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * (D / 256) * sbb;
        gu[r] = q8 ? dot_row_q8(e.gu_code, row, D, xq.data(), e8p) : dot_row(e.gu_code, row, D, x_rot, e8p);
    }
}

void expert_act(const ExpertSlab& e, int I, const float* gu, float lim, bool post_silu, float* act) {
    for (int i = 0; i < I; ++i) {
        const uint16_t h = static_cast<uint16_t>(e.body[2 * i] | (e.body[2 * i + 1] << 8));
        act[i] = q4_swiglu(gu[i], gu[I + i], lim, post_silu ? 1 : 0) / half_to_float(h);
    }
    fwht128(act, act, I);
}

void expert_dn(const ExpertSlab& e, int D, int I, const float* act, bool q8, float* ye, const uint8_t* e8p) {
    const int sbb = sb_bytes(e.dn_code);
    const uint8_t* W = e.body + e.dn_off;
    std::vector<Q8Block> aq;
    if (q8) {
        aq.resize(I / 64);
        quant_q8(act, aq.data(), I);
    }
    for (int r = 0; r < D; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * (I / 256) * sbb;
        ye[r] = q8 ? dot_row_q8(e.dn_code, row, I, aq.data(), e8p) : dot_row(e.dn_code, row, I, act, e8p);
    }
}

void expert_forward(const ExpertSlab& e, int D, int I, const float* x_rot, float lim, bool post_silu, bool q8, float* ye, const uint8_t* e8p) {
    std::vector<float> gu(2 * I), act(I);
    expert_gu(e, D, I, x_rot, q8, gu.data(), e8p);
    expert_act(e, I, gu.data(), lim, post_silu, act.data());
    expert_dn(e, D, I, act.data(), q8, ye, e8p);
}

// ================================================================================================
// SpecMoEOff++ Persistent Multi-Core CPU MoE Worker Pool + SIMD (AVX-512 / AVX2 / NEON / Scalar)
// + Mapped-Host Doorbell Listener
// ================================================================================================

namespace {

inline void spec_cpu_pause() {
#if Q4_SPECMOEOFF_X86
    _mm_pause();
#elif Q4_SPECMOEOFF_NEON && (defined(__GNUC__) || defined(__clang__))
    asm volatile("yield" ::: "memory");
#endif
}

inline float spec_div255_exact(uint32_t u) {
    const float uf = static_cast<float>(u);
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = std::fmaf(-q, 255.0f, uf);
    return std::fmaf(r, rcp, q);
}

Rdna23Tables build_spec_tables() {
    Rdna23Tables t{};
    for (uint32_t u = 0; u < 256; ++u) t.div255[u] = spec_div255_exact(u);
    const uint8_t* tab = e8p_table();
    for (int i = 0; i < 256; ++i) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= static_cast<uint64_t>(tab[i * 8 + j]) << (8 * j);
        t.e8p_u64[i] = v;
    }
    for (int b = 0; b < 256; ++b) {
        uint64_t v = 0;
        if (b < 243) {
            int x = b;
            for (int j = 0; j < 5; ++j) {
                const uint8_t tr = static_cast<uint8_t>((x % 3) - 1);
                v |= static_cast<uint64_t>(tr) << (8 * j);
                x /= 3;
            }
        }
        t.s15_u64[b] = v;
    }
    return t;
}

const Rdna23Tables& spec_tables() {
    static const Rdna23Tables t = build_spec_tables();
    return t;
}

int spec_detect_threads() {
    if (const char* e = std::getenv("STRATA_Q4_SPECMOEOFF_THREADS")) {
        const int v = std::atoi(e);
        if (v > 0) return std::min(v, 64);
    }
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 8;
#ifdef __linux__
    bool smt = false;
    if (FILE* f = std::fopen("/sys/devices/system/cpu/smt/active", "r")) {
        const int c = std::fgetc(f);
        std::fclose(f);
        smt = (c == '1');
    }
    if (smt && hw >= 2) return static_cast<int>(std::min(16u, hw / 2));
    return static_cast<int>(std::min(16u, hw));
#else
    if (hw >= 16) return static_cast<int>(std::min(16u, hw / 2));
    return static_cast<int>(std::min(16u, hw));
#endif
}

bool spec_avx2_supported() {
#if Q4_SPECMOEOFF_HAVE_AVX2_TARGET
    static const bool ok = []() -> bool {
#if defined(__SYCL_DEVICE_ONLY__)   // engine/sycl compiles this host-only file with -fsycl: the SPIR-V pass has no x86 CPU builtins
        return false;
#else
        __builtin_cpu_init();
        // ROCm 5.7's clang 17 has no "f16c" in __builtin_cpu_supports (newer clang does), so the
        // probe cannot name it. Every CPU with AVX2 + FMA also has F16C, and the kernels below are
        // compiled with __attribute__((target("avx2,fma,f16c"))) anyway, so the code would fail to
        // build or run on a CPU without it. Dropping only the runtime probe keeps the same behaviour.
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    }();
    return ok;
#elif Q4_SPECMOEOFF_HAVE_AVX2_TU
    static const bool ok = []() -> bool {   // cpuid: AVX2, FMA, F16C and the OS saving the YMM state
        int r[4];
        __cpuidex(r, 0, 0);
        if (r[0] < 7) return false;
        __cpuidex(r, 1, 0);
        const unsigned ecx1 = static_cast<unsigned>(r[2]);
        if (!((ecx1 >> 27) & 1u) || !((ecx1 >> 12) & 1u) || !((ecx1 >> 29) & 1u)) return false;   // OSXSAVE, FMA, F16C
        if ((_xgetbv(0) & 0x6) != 0x6) return false;
        __cpuidex(r, 7, 0);
        return ((static_cast<unsigned>(r[1]) >> 5) & 1u) != 0;   // AVX2
    }();
    return ok;
#else
    return false;
#endif
}

// Unpack one 256-weight superblock directly into transposed int32 qt[8][32] where qt[j][l] = q[8*l + j].
// Uses fast LUTs for S1.5 (code 1) and E8P (code 7) and direct bit unpack for codes 2..6 and 8.
inline void unpack_sb_transposed(int code, const uint8_t* pl, const Rdna23Tables& tab, const uint8_t* e8p, int32_t qt[8][32]) {
    switch (code) {
    case 1: {
        // S1.5: 5 trits per byte, 52 bytes -> 256 trits
        int8_t tmp[260];
        for (int k = 0; k < 52; ++k) {
            const uint64_t v = tab.s15_u64[pl[k]];
            tmp[5 * k + 0] = static_cast<int8_t>(v & 0xFFu);
            tmp[5 * k + 1] = static_cast<int8_t>((v >> 8) & 0xFFu);
            tmp[5 * k + 2] = static_cast<int8_t>((v >> 16) & 0xFFu);
            tmp[5 * k + 3] = static_cast<int8_t>((v >> 24) & 0xFFu);
            tmp[5 * k + 4] = static_cast<int8_t>((v >> 32) & 0xFFu);
        }
        for (int l = 0; l < 32; ++l) {
            const int8_t* p = tmp + 8 * l;
            for (int j = 0; j < 8; ++j) qt[j][l] = static_cast<int32_t>(p[j]);
        }
        break;
    }
    case 2:
        for (int l = 0; l < 32; ++l) {
            const uint8_t b0 = pl[2 * l], b1 = pl[2 * l + 1];
            qt[0][l] = b0 & 3;
            qt[1][l] = (b0 >> 2) & 3;
            qt[2][l] = (b0 >> 4) & 3;
            qt[3][l] = (b0 >> 6) & 3;
            qt[4][l] = b1 & 3;
            qt[5][l] = (b1 >> 2) & 3;
            qt[6][l] = (b1 >> 4) & 3;
            qt[7][l] = (b1 >> 6) & 3;
        }
        break;
    case 3:
        for (int l = 0; l < 32; ++l) {
            const uint8_t b0 = pl[2 * l], b1 = pl[2 * l + 1], hi = pl[64 + l];
            qt[0][l] = (b0 & 3) | ((hi & 1) << 2);
            qt[1][l] = ((b0 >> 2) & 3) | (((hi >> 1) & 1) << 2);
            qt[2][l] = ((b0 >> 4) & 3) | (((hi >> 2) & 1) << 2);
            qt[3][l] = ((b0 >> 6) & 3) | (((hi >> 3) & 1) << 2);
            qt[4][l] = (b1 & 3) | (((hi >> 4) & 1) << 2);
            qt[5][l] = ((b1 >> 2) & 3) | (((hi >> 5) & 1) << 2);
            qt[6][l] = ((b1 >> 4) & 3) | (((hi >> 6) & 1) << 2);
            qt[7][l] = ((b1 >> 6) & 3) | (((hi >> 7) & 1) << 2);
        }
        break;
    case 4:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            qt[0][l] = p[0] & 15; qt[1][l] = p[0] >> 4;
            qt[2][l] = p[1] & 15; qt[3][l] = p[1] >> 4;
            qt[4][l] = p[2] & 15; qt[5][l] = p[2] >> 4;
            qt[6][l] = p[3] & 15; qt[7][l] = p[3] >> 4;
        }
        break;
    case 5:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            const uint8_t hi = pl[128 + l];
            qt[0][l] = (p[0] & 15) | ((hi & 1) << 4);
            qt[1][l] = (p[0] >> 4) | (((hi >> 1) & 1) << 4);
            qt[2][l] = (p[1] & 15) | (((hi >> 2) & 1) << 4);
            qt[3][l] = (p[1] >> 4) | (((hi >> 3) & 1) << 4);
            qt[4][l] = (p[2] & 15) | (((hi >> 4) & 1) << 4);
            qt[5][l] = (p[2] >> 4) | (((hi >> 5) & 1) << 4);
            qt[6][l] = (p[3] & 15) | (((hi >> 6) & 1) << 4);
            qt[7][l] = (p[3] >> 4) | (((hi >> 7) & 1) << 4);
        }
        break;
    case 6:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            const uint8_t h0 = pl[128 + 2 * l], h1 = pl[128 + 2 * l + 1];
            qt[0][l] = (p[0] & 15) | ((h0 & 3) << 4);
            qt[1][l] = (p[0] >> 4) | (((h0 >> 2) & 3) << 4);
            qt[2][l] = (p[1] & 15) | (((h0 >> 4) & 3) << 4);
            qt[3][l] = (p[1] >> 4) | (((h0 >> 6) & 3) << 4);
            qt[4][l] = (p[2] & 15) | ((h1 & 3) << 4);
            qt[5][l] = (p[2] >> 4) | (((h1 >> 2) & 3) << 4);
            qt[6][l] = (p[3] & 15) | (((h1 >> 4) & 3) << 4);
            qt[7][l] = (p[3] >> 4) | (((h1 >> 6) & 3) << 4);
        }
        break;
    case 7: {
        const uint8_t* et = e8p ? e8p : e8p_table();
        for (int l = 0; l < 32; ++l) {
            const int idx = pl[2 * l], sg = pl[2 * l + 1];
            const uint8_t* m = et + idx * 8;
            for (int j = 0; j < 8; ++j) {
                const int v = m[j];
                qt[j][l] = ((sg >> j) & 1) ? -v : v;
            }
        }
        break;
    }
    case 8:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 8 * l;
            for (int j = 0; j < 8; ++j) qt[j][l] = static_cast<int8_t>(p[j]);
        }
        break;
    default:
        for (int j = 0; j < 8; ++j)
            for (int l = 0; l < 32; ++l) qt[j][l] = 0;
        break;
    }
}

void transpose_vec_scalar(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* s = src + sb * 256;
        float* d = dst + sb * 256;
        for (int l = 0; l < 32; ++l)
            for (int j = 0; j < 8; ++j) d[j * 32 + l] = s[8 * l + j];
    }
}

#if Q4_SPECMOEOFF_HAVE_AVX2_TARGET
__attribute__((target("avx2,fma,f16c")))
void spec_avx2_transpose_vec(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* s = src + sb * 256;
        float* d = dst + sb * 256;
        for (int b = 0; b < 4; ++b) {
            const float* p = s + b * 64;
            __m256 r0 = _mm256_loadu_ps(p + 0);
            __m256 r1 = _mm256_loadu_ps(p + 8);
            __m256 r2 = _mm256_loadu_ps(p + 16);
            __m256 r3 = _mm256_loadu_ps(p + 24);
            __m256 r4 = _mm256_loadu_ps(p + 32);
            __m256 r5 = _mm256_loadu_ps(p + 40);
            __m256 r6 = _mm256_loadu_ps(p + 48);
            __m256 r7 = _mm256_loadu_ps(p + 56);

            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);

            __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            _mm256_store_ps(d + 0 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x20));
            _mm256_store_ps(d + 1 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x20));
            _mm256_store_ps(d + 2 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x20));
            _mm256_store_ps(d + 3 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x20));
            _mm256_store_ps(d + 4 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x31));
            _mm256_store_ps(d + 5 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x31));
            _mm256_store_ps(d + 6 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x31));
            _mm256_store_ps(d + 7 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x31));
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
void spec_avx2_fwht128_transpose(float* act, int I, float* act_t) {
    const __m256 vnorm = _mm256_set1_ps(kNorm128);
    for (int b = 0; b < I / 128; ++b) {
        float* v = act + b * 128;
        // Stages h = 1, 2, 4 in scalar or shuffle; h = 8, 16, 32, 64 in 8-wide AVX2
        for (int h = 1; h < 8; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        for (int h = 8; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; j += 8) {
                    const __m256 a = _mm256_loadu_ps(v + j);
                    const __m256 c = _mm256_loadu_ps(v + j + h);
                    _mm256_storeu_ps(v + j, _mm256_add_ps(a, c));
                    _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, c));
                }
            }
        }
        for (int i = 0; i < 128; i += 8) {
            _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vnorm));
        }
    }
    spec_avx2_transpose_vec(act, I, act_t);
}

__attribute__((target("avx2,fma,f16c")))
void spec_avx2_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb,
                        const float* const* x_t_ptrs, int nt, const Rdna23Tables& tab,
                        const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    const int sbb = sb_bytes(code);
    const size_t row_bytes = static_cast<size_t>(nsb) * sbb;
    const float half = sk_half(code);
    const bool has_half = (half != 0.0f);
    const __m256 vhalf = _mm256_set1_ps(half);

    alignas(32) int32_t qt[8][32];
    __m256 acc[16][4];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            acc[t][0] = _mm256_setzero_ps();
            acc[t][1] = _mm256_setzero_ps();
            acc[t][2] = _mm256_setzero_ps();
            acc[t][3] = _mm256_setzero_ps();
        }
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * sbb;
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));
            const __m256 eff[4] = {
                _mm256_set1_ps(D * tab.div255[blk[2]]),
                _mm256_set1_ps(D * tab.div255[blk[3]]),
                _mm256_set1_ps(D * tab.div255[blk[4]]),
                _mm256_set1_ps(D * tab.div255[blk[5]]),
            };
            unpack_sb_transposed(code, blk + 6, tab, e8p, qt);

            __m256 qf[4][8];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 8; ++j) {
                    __m256 v = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(&qt[j][g * 8])));
                    if (has_half) v = _mm256_sub_ps(v, vhalf);
                    qf[g][j] = v;
                }
            }

            const int sb_off = sb * 256;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_t_ptrs[t] + sb_off;
                for (int g = 0; g < 4; ++g) {
                    __m256 s = _mm256_setzero_ps();
                    s = _mm256_fmadd_ps(qf[g][0], _mm256_load_ps(xt + 0 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][1], _mm256_load_ps(xt + 1 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][2], _mm256_load_ps(xt + 2 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][3], _mm256_load_ps(xt + 3 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][4], _mm256_load_ps(xt + 4 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][5], _mm256_load_ps(xt + 5 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][6], _mm256_load_ps(xt + 6 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][7], _mm256_load_ps(xt + 7 * 32 + g * 8), s);
                    acc[t][g] = _mm256_fmadd_ps(eff[g], s, acc[t][g]);
                }
            }
        }
        // Exact 32-lane XOR butterfly reduction (16, 8, 4, 2, 1) matching GPU warp_sum bit-for-bit
        for (int t = 0; t < nt; ++t) {
            const __m256 v16_lo = _mm256_add_ps(acc[t][0], acc[t][2]);
            const __m256 v16_hi = _mm256_add_ps(acc[t][1], acc[t][3]);
            const __m256 v8 = _mm256_add_ps(v16_lo, v16_hi);
            const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1));
            const __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
            const __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = _mm_cvtss_f32(v1);
        }
    }
}
#endif  // Q4_SPECMOEOFF_HAVE_AVX2_TARGET

#if Q4_SPECMOEOFF_HAVE_AVX2_TU
void spec_avx2_transpose_vec(const float* src, int K, float* dst) { spec_avx2_tu_transpose_vec(src, K, dst); }
void spec_avx2_fwht128_transpose(float* act, int I, float* act_t) { spec_avx2_tu_fwht128_transpose(act, I, act_t); }
void spec_avx2_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb,
                        const float* const* x_t_ptrs, int nt, const Rdna23Tables& tab,
                        const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    spec_avx2_tu_dot_rows(code, sb_bytes(code), sk_half(code), wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p ? e8p : e8p_table(), out_base, out_stride,
                          out_row_base);
}
#endif  // Q4_SPECMOEOFF_HAVE_AVX2_TU

#if Q4_SPECMOEOFF_NEON
void spec_neon_fwht128_transpose(float* act, int I, float* act_t) {
    const float32x4_t vnorm = vdupq_n_f32(kNorm128);
    for (int b = 0; b < I / 128; ++b) {
        float* v = act + b * 128;
        for (int h = 1; h < 4; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        for (int h = 4; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; j += 4) {
                    const float32x4_t a = vld1q_f32(v + j);
                    const float32x4_t c = vld1q_f32(v + j + h);
                    vst1q_f32(v + j, vaddq_f32(a, c));
                    vst1q_f32(v + j + h, vsubq_f32(a, c));
                }
            }
        }
        for (int i = 0; i < 128; i += 4) {
            vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vnorm));
        }
    }
    transpose_vec_scalar(act, I, act_t);
}

void spec_neon_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb,
                        const float* const* x_t_ptrs, int nt, const Rdna23Tables& tab,
                        const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    const int sbb = sb_bytes(code);
    const size_t row_bytes = static_cast<size_t>(nsb) * sbb;
    const float half = sk_half(code);
    const bool has_half = (half != 0.0f);
    const float32x4_t vhalf = vdupq_n_f32(half);

    alignas(16) int32_t qt[8][32];
    float32x4_t acc[16][8];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < 8; ++k) acc[t][k] = vdupq_n_f32(0.0f);

        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * sbb;
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = half_to_float(dh);
            const float32x4_t eff[4] = {
                vdupq_n_f32(D * tab.div255[blk[2]]),
                vdupq_n_f32(D * tab.div255[blk[3]]),
                vdupq_n_f32(D * tab.div255[blk[4]]),
                vdupq_n_f32(D * tab.div255[blk[5]]),
            };
            unpack_sb_transposed(code, blk + 6, tab, e8p, qt);
            float32x4_t qf[8][8];
            for (int k = 0; k < 8; ++k) {
                for (int j = 0; j < 8; ++j) {
                    float32x4_t v = vcvtq_f32_s32(vld1q_s32(&qt[j][k * 4]));
                    if (has_half) v = vsubq_f32(v, vhalf);
                    qf[k][j] = v;
                }
            }
            const int sb_off = sb * 256;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_t_ptrs[t] + sb_off;
                for (int k = 0; k < 8; ++k) {
                    float32x4_t s = vdupq_n_f32(0.0f);
                    for (int j = 0; j < 8; ++j) s = vfmaq_f32(s, qf[k][j], vld1q_f32(xt + j * 32 + k * 4));
                    acc[t][k] = vfmaq_f32(acc[t][k], eff[k >> 1], s);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            float32x4_t v16[4];
            for (int k = 0; k < 4; ++k) v16[k] = vaddq_f32(acc[t][k], acc[t][k + 4]);
            float32x4_t v8_0 = vaddq_f32(v16[0], v16[2]);
            float32x4_t v8_1 = vaddq_f32(v16[1], v16[3]);
            float32x4_t v4 = vaddq_f32(v8_0, v8_1);
            alignas(16) float tmp[4];
            vst1q_f32(tmp, v4);
            const float v2_0 = tmp[0] + tmp[2];
            const float v2_1 = tmp[1] + tmp[3];
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = v2_0 + v2_1;
        }
    }
}
#endif  // Q4_SPECMOEOFF_NEON

void spec_scalar_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb,
                          const float* const* x_ptrs, int nt, const uint8_t* e8p,
                          float* out_base, int out_stride, int out_row_base) {
    const int sbb = sb_bytes(code);
    const int K = nsb * 256;
    const size_t row_bytes = static_cast<size_t>(nsb) * sbb;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = dot_row(code, row, K, x_ptrs[t], e8p);
        }
    }
}

void spec_scalar_dot_rows_q8(int code, const uint8_t* wbase, int r0, int r1, int nsb,
                             const Q8Block* const* xq_ptrs, int nt, const uint8_t* e8p,
                             float* out_base, int out_stride, int out_row_base) {
    const int sbb = sb_bytes(code);
    const int K = nsb * 256;
    const size_t row_bytes = static_cast<size_t>(nsb) * sbb;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = dot_row_q8(code, row, K, xq_ptrs[t], e8p);
        }
    }
}

struct SpecMissedGroup {
    ExpertSlab slab{};
    int gu_chunks = 0;
    int dn_chunks = 0;
    int n_pairs = 0;
    int pair_base = 0;
    uint16_t pairs[16]{};
    uint16_t tok_ids[16]{};
};

struct SpecAlign64Float {
    std::vector<float> raw;
    float* aligned = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n <= cap && aligned) return;
        raw.resize(n + 16);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        p = (p + 63ull) & ~63ull;
        aligned = reinterpret_cast<float*>(p);
        cap = n;
    }
};

}  // namespace

CpuMoeIsa detect_cpu_moe_isa() {
#if Q4_SPECMOEOFF_HAVE_AVX512
    if (rdna23_avx512_supported()) return CpuMoeIsa::Avx512;
#endif
#if Q4_SPECMOEOFF_HAVE_AVX2
    if (spec_avx2_supported()) return CpuMoeIsa::Avx2;
#endif
#if Q4_SPECMOEOFF_NEON
    return CpuMoeIsa::Neon;
#endif
    return CpuMoeIsa::Scalar;
}

const char* cpu_moe_isa_name(CpuMoeIsa isa) {
    switch (isa) {
    case CpuMoeIsa::Avx512: return "AVX-512";
    case CpuMoeIsa::Avx2:   return "AVX2+FMA+F16C";
    case CpuMoeIsa::Neon:   return "ARM64-NEON";
    default:                return "Scalar";
    }
}

struct SpecMoeCpuPool::Impl {
    static constexpr int kRowChunk = 64;

    int n_threads = 1;
    CpuMoeIsa isa = CpuMoeIsa::Scalar;
    int max_tokens = 16, top_k = 8, D = 2048, I = 512;
    const uint8_t* e8p = nullptr;
    const Rdna23Tables& tab = spec_tables();

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};

    alignas(64) std::atomic<uint64_t> job_epoch{0};
    alignas(64) std::atomic<int> workers_parked{0};
    alignas(64) std::atomic<int> next_gu_task{0};
    alignas(64) std::atomic<int> next_act_task{0};
    alignas(64) std::atomic<int> next_dn_task{0};
    alignas(64) std::atomic<int> phase_done[3]{};

    // Per-layer scratch
    SpecAlign64Float xr_t;
    SpecAlign64Float gu_buf;
    SpecAlign64Float act_t;
    std::vector<Q8Block> xr_q8;
    std::vector<Q8Block> act_q8;
    std::vector<SpecMissedGroup> groups;
    std::vector<int> pair_to_group;
    std::vector<int> tok_to_xslot;

    // Doorbell watcher state
    std::thread db_thread;
    std::atomic<bool> db_stop{false};
    std::atomic<bool> db_armed{false};
    DoorbellBlock* db_ptr = nullptr;
    const ExpertSlab* const* db_slabs_ptr = nullptr;
    int db_n_layers = 0;
    int db_n_exp = 0;

    struct ActiveJob {
        int N = 0, top_k = 0, D = 0, I = 0;
        int n_groups = 0, n_missed_pairs = 0;
        int total_gu_tasks = 0, total_dn_tasks = 0;
        float lim = 0.0f;
        bool post_silu = false;
        bool use_q8 = false;
        const float* xr_raw = nullptr;
        float* ye_out = nullptr;
    } job;

    void worker_exec(int tid) {
        (void)tid;
        const int D_cur = job.D, I_cur = job.I;
        const int nsb_d = D_cur >> 8, nsb_i = I_cur >> 8;
        const int gu_rows = 2 * I_cur;
        const int n_groups = job.n_groups;
        const int n_pairs = job.n_missed_pairs;
        const int total_gu = job.total_gu_tasks;
        const int total_dn = job.total_dn_tasks;
        const bool q8 = job.use_q8;

        // Phase A: Gate/Up
        for (;;) {
            const int t = next_gu_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_gu) break;
            int rem = t, gidx = 0;
            while (gidx < n_groups && rem >= groups[gidx].gu_chunks) {
                rem -= groups[gidx].gu_chunks;
                ++gidx;
            }
            const SpecMissedGroup& g = groups[gidx];
            const int r0 = rem * kRowChunk;
            const int r1 = std::min(gu_rows, r0 + kRowChunk);
            float* gu_dst = gu_buf.aligned + static_cast<size_t>(g.pair_base) * gu_rows;
            if (q8) {
                const Q8Block* xqp[16];
                const int nb_d = D_cur >> 6;
                for (int k = 0; k < g.n_pairs; ++k) xqp[k] = xr_q8.data() + static_cast<size_t>(tok_to_xslot[g.tok_ids[k]]) * nb_d;
                spec_scalar_dot_rows_q8(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xqp, g.n_pairs, e8p, gu_dst, gu_rows, 0);
            } else if (isa == CpuMoeIsa::Scalar) {
                const float* xp[16];
                for (int k = 0; k < g.n_pairs; ++k) xp[k] = job.xr_raw + static_cast<size_t>(g.tok_ids[k]) * D_cur;
                spec_scalar_dot_rows(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xp, g.n_pairs, e8p, gu_dst, gu_rows, 0);
            } else {
                const float* xpt[16];
                for (int k = 0; k < g.n_pairs; ++k) xpt[k] = xr_t.aligned + static_cast<size_t>(tok_to_xslot[g.tok_ids[k]]) * D_cur;
#if Q4_SPECMOEOFF_HAVE_AVX512
                if (isa == CpuMoeIsa::Avx512) {
                    r23_avx512_dot_rows(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xpt, g.n_pairs, tab, e8p, gu_dst, gu_rows, 0);
                } else
#endif
#if Q4_SPECMOEOFF_HAVE_AVX2
                if (isa == CpuMoeIsa::Avx2) {
                    spec_avx2_dot_rows(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xpt, g.n_pairs, tab, e8p, gu_dst, gu_rows, 0);
                } else
#endif
#if Q4_SPECMOEOFF_NEON
                if (isa == CpuMoeIsa::Neon) {
                    spec_neon_dot_rows(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xpt, g.n_pairs, tab, e8p, gu_dst, gu_rows, 0);
                } else
#endif
                {
                    const float* xp[16];
                    for (int k = 0; k < g.n_pairs; ++k) xp[k] = job.xr_raw + static_cast<size_t>(g.tok_ids[k]) * D_cur;
                    spec_scalar_dot_rows(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xp, g.n_pairs, e8p, gu_dst, gu_rows, 0);
                }
            }
        }
        if (n_threads > 1) {
            phase_done[0].fetch_add(1, std::memory_order_acq_rel);
            while (phase_done[0].load(std::memory_order_acquire) < n_threads) spec_cpu_pause();
        }

        // Phase B: SwiGLU / S_xd + FWHT-128 (+ transpose or Q8 quant)
        alignas(64) float act_tmp[2048];
        const int nb_i = I_cur >> 6;
        for (;;) {
            const int p_local = next_act_task.fetch_add(1, std::memory_order_relaxed);
            if (p_local >= n_pairs) break;
            const SpecMissedGroup& g = groups[pair_to_group[p_local]];
            const float* gu_src = gu_buf.aligned + static_cast<size_t>(p_local) * gu_rows;
            if (q8) {
                expert_act(g.slab, I_cur, gu_src, job.lim, job.post_silu, act_tmp);
                quant_q8(act_tmp, act_q8.data() + static_cast<size_t>(p_local) * nb_i, I_cur);
            } else if (isa == CpuMoeIsa::Scalar) {
                expert_act(g.slab, I_cur, gu_src, job.lim, job.post_silu, act_t.aligned + static_cast<size_t>(p_local) * I_cur);
            } else {
                for (int i = 0; i < I_cur; ++i) {
                    const uint16_t h = static_cast<uint16_t>(g.slab.body[2 * i] | (g.slab.body[2 * i + 1] << 8));
                    act_tmp[i] = q4_swiglu(gu_src[i], gu_src[I_cur + i], job.lim, job.post_silu ? 1 : 0) / half_to_float(h);
                }
                float* act_dst = act_t.aligned + static_cast<size_t>(p_local) * I_cur;
#if Q4_SPECMOEOFF_HAVE_AVX512
                if (isa == CpuMoeIsa::Avx512) {
                    r23_avx512_fwht128_transpose(act_tmp, I_cur, act_dst);
                } else
#endif
#if Q4_SPECMOEOFF_HAVE_AVX2
                if (isa == CpuMoeIsa::Avx2) {
                    spec_avx2_fwht128_transpose(act_tmp, I_cur, act_dst);
                } else
#endif
#if Q4_SPECMOEOFF_NEON
                if (isa == CpuMoeIsa::Neon) {
                    spec_neon_fwht128_transpose(act_tmp, I_cur, act_dst);
                } else
#endif
                {
                    fwht128(act_tmp, act_dst, I_cur);
                }
            }
        }
        if (n_threads > 1) {
            phase_done[1].fetch_add(1, std::memory_order_acq_rel);
            while (phase_done[1].load(std::memory_order_acquire) < n_threads) spec_cpu_pause();
        }

        // Phase C: Down projection
        for (;;) {
            const int t = next_dn_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_dn) break;
            int rem = t, gidx = 0;
            while (gidx < n_groups && rem >= groups[gidx].dn_chunks) {
                rem -= groups[gidx].dn_chunks;
                ++gidx;
            }
            const SpecMissedGroup& g = groups[gidx];
            const int r0 = rem * kRowChunk;
            const int r1 = std::min(D_cur, r0 + kRowChunk);
            alignas(64) float chunk_ye[16 * kRowChunk];
            if (q8) {
                const Q8Block* aqp[16];
                for (int k = 0; k < g.n_pairs; ++k) aqp[k] = act_q8.data() + static_cast<size_t>(g.pair_base + k) * nb_i;
                spec_scalar_dot_rows_q8(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, aqp, g.n_pairs, e8p, chunk_ye, kRowChunk, r0);
            } else {
                const float* apt[16];
                for (int k = 0; k < g.n_pairs; ++k) apt[k] = act_t.aligned + static_cast<size_t>(g.pair_base + k) * I_cur;
#if Q4_SPECMOEOFF_HAVE_AVX512
                if (isa == CpuMoeIsa::Avx512) {
                    r23_avx512_dot_rows(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, apt, g.n_pairs, tab, e8p, chunk_ye, kRowChunk, r0);
                } else
#endif
#if Q4_SPECMOEOFF_HAVE_AVX2
                if (isa == CpuMoeIsa::Avx2) {
                    spec_avx2_dot_rows(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, apt, g.n_pairs, tab, e8p, chunk_ye, kRowChunk, r0);
                } else
#endif
#if Q4_SPECMOEOFF_NEON
                if (isa == CpuMoeIsa::Neon) {
                    spec_neon_dot_rows(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, apt, g.n_pairs, tab, e8p, chunk_ye, kRowChunk, r0);
                } else
#endif
                {
                    spec_scalar_dot_rows(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, apt, g.n_pairs, e8p, chunk_ye, kRowChunk, r0);
                }
            }
            for (int k = 0; k < g.n_pairs; ++k) {
                std::memcpy(job.ye_out + static_cast<size_t>(g.pairs[k]) * D_cur + r0, chunk_ye + static_cast<size_t>(k) * kRowChunk,
                            static_cast<size_t>(r1 - r0) * sizeof(float));
            }
        }
        if (n_threads > 1) {
            phase_done[2].fetch_add(1, std::memory_order_acq_rel);
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t cur = job_epoch.load(std::memory_order_acquire);
            while (cur == seen) {
                if (stop.load(std::memory_order_relaxed)) return;
                for (int i = 0; i < 64; ++i) spec_cpu_pause();
                cur = job_epoch.load(std::memory_order_acquire);
                if (cur != seen) break;
                if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() >= 200) {
                    workers_parked.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop.load(std::memory_order_relaxed) || job_epoch.load(std::memory_order_acquire) != seen; });
                    lk.unlock();
                    workers_parked.fetch_sub(1, std::memory_order_relaxed);
                    if (stop.load(std::memory_order_relaxed)) return;
                    cur = job_epoch.load(std::memory_order_acquire);
                    break;
                }
            }
            seen = cur;
            worker_exec(tid);
        }
    }

    int run_layer_impl(const ExpertSlab* host_slabs, int n_exp, const int* ridx, int N, int top_k_in, int D_in, int I_in,
                       const float* xr, float* ye_out, int* missed_pairs_out, const uint8_t* expert_mask,
                       float lim, bool post_silu, bool use_q8) {
        if (n_threads <= 0 || N <= 0) return 0;
        const int P = N * top_k_in;
        int exp_to_group[1024];
        const int ecap = std::min(n_exp, 1024);
        for (int i = 0; i < ecap; ++i) exp_to_group[i] = -1;

        groups.clear();
        int n_missed = 0;
        int tok_used[64] = {};
        for (int p = 0; p < P; ++p) {
            const int e = ridx[p];
            if (e < 0 || e >= n_exp) continue;
            if (expert_mask && !expert_mask[e]) continue;
            const ExpertSlab& sl = host_slabs[e];
            if (!sl.body) continue;

            int gidx = (e < 1024) ? exp_to_group[e] : -1;
            if (gidx >= 0 && groups[gidx].n_pairs >= 16) gidx = -1;
            if (gidx < 0) {
                for (size_t k = 0; k < groups.size(); ++k) {
                    if (groups[k].slab.body == sl.body && groups[k].n_pairs < 16) { gidx = static_cast<int>(k); break; }
                }
            }
            if (gidx < 0) {
                gidx = static_cast<int>(groups.size());
                if (e < 1024) exp_to_group[e] = gidx;
                SpecMissedGroup mg;
                mg.slab = sl;
                mg.gu_chunks = (2 * I_in + kRowChunk - 1) / kRowChunk;
                mg.dn_chunks = (D_in + kRowChunk - 1) / kRowChunk;
                mg.n_pairs = 0;
                groups.push_back(mg);
            }
            SpecMissedGroup& mg = groups[gidx];
            const int tok = p / top_k_in;
            mg.pairs[mg.n_pairs] = static_cast<uint16_t>(p);
            mg.tok_ids[mg.n_pairs] = static_cast<uint16_t>(tok);
            ++mg.n_pairs;
            if (tok < 64) tok_used[tok] = 1;
            if (missed_pairs_out) missed_pairs_out[n_missed] = p;
            ++n_missed;
        }
        if (n_missed == 0) return 0;

        xr_t.ensure(static_cast<size_t>(N) * D_in);
        gu_buf.ensure(static_cast<size_t>(n_missed) * 2 * I_in);
        act_t.ensure(static_cast<size_t>(n_missed) * I_in);
        if (static_cast<int>(tok_to_xslot.size()) < N) tok_to_xslot.resize(N);

        if (use_q8) {
            xr_q8.resize(static_cast<size_t>(N) * (D_in >> 6));
            act_q8.resize(static_cast<size_t>(n_missed) * (I_in >> 6));
        }

        int xslot = 0;
        for (int t = 0; t < N; ++t) {
            if (t < 64 && !tok_used[t]) continue;
            tok_to_xslot[t] = xslot;
            if (use_q8) {
                quant_q8(xr + static_cast<size_t>(t) * D_in, xr_q8.data() + static_cast<size_t>(xslot) * (D_in >> 6), D_in);
            } else if (isa != CpuMoeIsa::Scalar) {
                float* dst = xr_t.aligned + static_cast<size_t>(xslot) * D_in;
#if Q4_SPECMOEOFF_HAVE_AVX512
                if (isa == CpuMoeIsa::Avx512) r23_avx512_transpose_vec(xr + static_cast<size_t>(t) * D_in, D_in, dst);
                else
#endif
#if Q4_SPECMOEOFF_HAVE_AVX2
                if (isa == CpuMoeIsa::Avx2) spec_avx2_transpose_vec(xr + static_cast<size_t>(t) * D_in, D_in, dst);
                else
#endif
                transpose_vec_scalar(xr + static_cast<size_t>(t) * D_in, D_in, dst);
            }
            ++xslot;
        }

        pair_to_group.resize(n_missed);
        int pbase = 0, total_gu = 0, total_dn = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            groups[g].pair_base = pbase;
            total_gu += groups[g].gu_chunks;
            total_dn += groups[g].dn_chunks;
            for (int k = 0; k < groups[g].n_pairs; ++k) pair_to_group[pbase + k] = static_cast<int>(g);
            pbase += groups[g].n_pairs;
        }

        job.N = N;
        job.top_k = top_k_in;
        job.D = D_in;
        job.I = I_in;
        job.n_groups = static_cast<int>(groups.size());
        job.n_missed_pairs = n_missed;
        job.total_gu_tasks = total_gu;
        job.total_dn_tasks = total_dn;
        job.lim = lim;
        job.post_silu = post_silu;
        job.use_q8 = use_q8;
        job.xr_raw = xr;
        job.ye_out = ye_out;

        next_gu_task.store(0, std::memory_order_relaxed);
        next_act_task.store(0, std::memory_order_relaxed);
        next_dn_task.store(0, std::memory_order_relaxed);
        phase_done[0].store(0, std::memory_order_relaxed);
        phase_done[1].store(0, std::memory_order_relaxed);
        phase_done[2].store(0, std::memory_order_relaxed);

        job_epoch.fetch_add(1, std::memory_order_seq_cst);
        if (n_threads > 1 && workers_parked.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }

        worker_exec(0);

        if (n_threads > 1) {
            while (phase_done[2].load(std::memory_order_acquire) < n_threads) spec_cpu_pause();
        }
        return n_missed;
    }

    void doorbell_loop() {
        DoorbellBlock* db = db_ptr;
        uint32_t last_seq = db->ack_seq;
        int missed_buf[DoorbellBlock::kMaxTokens * DoorbellBlock::kMaxTopK];
        auto last_active = std::chrono::steady_clock::now();
        while (!db_stop.load(std::memory_order_acquire)) {
            const uint32_t cur = db->req_seq;
            if (cur == last_seq) {
                for (int i = 0; i < 32; ++i) spec_cpu_pause();
                if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - last_active).count() > 2000) {
                    std::this_thread::yield();
                }
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            last_active = std::chrono::steady_clock::now();
            const int il = db->layer_idx;
            const int N_cur = db->N;
            const int tk = db->top_k;
            const int D_cur = db->D;
            const int I_cur = db->I;
            const bool q8 = db->use_q8 != 0;
            const int P = N_cur * tk;
            for (int p = 0; p < P && p < DoorbellBlock::kMaxTokens * DoorbellBlock::kMaxTopK; ++p) db->pair_computed[p] = 0;
            int n_missed = 0;
            const ExpertSlab* all_slabs = db_slabs_ptr ? *db_slabs_ptr : nullptr;
            if (all_slabs && il >= 0 && il < db_n_layers && N_cur > 0 && N_cur <= DoorbellBlock::kMaxTokens && D_cur <= DoorbellBlock::kMaxD) {
                n_missed = run_layer_impl(all_slabs + static_cast<size_t>(il) * db_n_exp, db_n_exp,
                                          const_cast<const int*>(db->ridx), N_cur, tk, D_cur, I_cur,
                                          const_cast<const float*>(db->xr), const_cast<float*>(db->ye_out),
                                          missed_buf, nullptr, 0.0f, false, q8);
                for (int i = 0; i < n_missed; ++i) {
                    const int p = missed_buf[i];
                    if (p >= 0 && p < DoorbellBlock::kMaxTokens * DoorbellBlock::kMaxTopK) db->pair_computed[p] = 1;
                }
            }
            db->n_missed_out = n_missed;
            std::atomic_thread_fence(std::memory_order_release);
            db->ack_seq = cur;
            last_seq = cur;
        }
    }
};

SpecMoeCpuPool::SpecMoeCpuPool() : p_(new Impl) {}
SpecMoeCpuPool::~SpecMoeCpuPool() { destroy(); delete p_; p_ = nullptr; }

bool SpecMoeCpuPool::init(int max_tokens, int top_k, int D, int I, const uint8_t* e8p, int force_threads, CpuMoeIsa force_isa) {
    destroy();
    Impl& S = *p_;
    S.max_tokens = std::max(16, max_tokens);
    S.top_k = std::max(8, top_k);
    S.D = D;
    S.I = I;
    S.e8p = e8p;
    S.n_threads = force_threads > 0 ? std::min(force_threads, 64) : spec_detect_threads();
    const CpuMoeIsa detected = detect_cpu_moe_isa();
    S.isa = (static_cast<int>(force_isa) < static_cast<int>(detected)) ? force_isa : detected;
    n_threads_ = S.n_threads;
    isa_ = S.isa;

    const size_t max_pairs = static_cast<size_t>(S.max_tokens) * S.top_k;
    S.xr_t.ensure(static_cast<size_t>(S.max_tokens) * D);
    S.gu_buf.ensure(max_pairs * 2 * I);
    S.act_t.ensure(max_pairs * I);
    S.groups.reserve(max_pairs);
    S.pair_to_group.reserve(max_pairs);
    S.tok_to_xslot.resize(S.max_tokens);

    S.stop.store(false, std::memory_order_relaxed);
    S.job_epoch.store(0, std::memory_order_relaxed);
    S.workers_parked.store(0, std::memory_order_relaxed);
    for (int tid = 1; tid < S.n_threads; ++tid) {
        S.workers.emplace_back([this, tid] { p_->worker_loop(tid); });
    }
    return true;
}

void SpecMoeCpuPool::destroy() {
    if (!p_) return;
    disarm_doorbell();
    Impl& S = *p_;
    if (!S.workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(S.mu);
            S.stop.store(true, std::memory_order_release);
            S.job_epoch.fetch_add(1, std::memory_order_seq_cst);
        }
        S.cv.notify_all();
        for (auto& th : S.workers) if (th.joinable()) th.join();
        S.workers.clear();
    }
    S.stop.store(false, std::memory_order_relaxed);
    n_threads_ = 0;
}

int SpecMoeCpuPool::run_layer(const ExpertSlab* host_slabs, int n_exp, const int* ridx, int N, int top_k, int D, int I,
                              const float* xr, float* ye_out, int* missed_pairs_out, const uint8_t* expert_mask,
                              float lim, bool post_silu, bool use_q8) {
    if (!p_) return 0;
    return p_->run_layer_impl(host_slabs, n_exp, ridx, N, top_k, D, I, xr, ye_out, missed_pairs_out, expert_mask, lim, post_silu, use_q8);
}

bool SpecMoeCpuPool::arm_doorbell(DoorbellBlock* db, const ExpertSlab* const* slab_table_ptr, int n_layers, int n_exp) {
    if (!p_ || !db || !slab_table_ptr || n_layers <= 0 || n_exp <= 0) return false;
    disarm_doorbell();
    Impl& S = *p_;
    S.db_ptr = db;
    S.db_slabs_ptr = slab_table_ptr;
    S.db_n_layers = n_layers;
    S.db_n_exp = n_exp;
    S.db_stop.store(false, std::memory_order_release);
    S.db_armed.store(true, std::memory_order_release);
    S.db_thread = std::thread([this] { p_->doorbell_loop(); });
    return true;
}

void SpecMoeCpuPool::disarm_doorbell() {
    if (!p_) return;
    Impl& S = *p_;
    if (S.db_thread.joinable()) {
        S.db_stop.store(true, std::memory_order_release);
        S.db_thread.join();
    }
    S.db_armed.store(false, std::memory_order_release);
    S.db_ptr = nullptr;
    S.db_slabs_ptr = nullptr;
}

bool SpecMoeCpuPool::doorbell_armed() const {
    return p_ && p_->db_armed.load(std::memory_order_acquire);
}

}  // namespace strata::q4lite::cpu
