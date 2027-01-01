// engine/src/glimmer/glimmer_cpu_ffn_base.cpp
// Baseline scalar CPU FFN kernels, runtime CPUID dispatch, and host-RAM KV attention partial.
// STRICTLY NO SIMD INTRINSICS (<immintrin.h> forbidden in this translation unit).

#include "glimmer_cpu_ffn.hpp"
#include "nc_iq_tables.hpp"

namespace strata::nemochonk::iq {
extern const uint64_t* const g_host_iq1s_grid       = iq1s_grid;
extern const uint64_t* const g_host_iq2xxs_grid     = iq2xxs_grid;
extern const uint64_t* const g_host_iq2xs_grid      = iq2xs_grid;
extern const uint64_t* const g_host_iq2s_grid       = iq2s_grid;
extern const uint32_t* const g_host_iq3xxs_grid     = iq3xxs_grid;
extern const uint32_t* const g_host_iq3s_grid       = iq3s_grid;
extern const int8_t*   const g_host_kvalues_iq4nl   = kvalues_iq4nl;
extern const int8_t*   const g_host_kvalues_mxfp4x2 = kvalues_mxfp4x2;
extern const uint8_t*  const g_host_ksigns_iq2xs    = ksigns_iq2xs;
extern const uint8_t*  const g_host_kmask_iq2xs     = kmask_iq2xs;
} // namespace strata::nemochonk::iq

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace strata::glimmer {
namespace {

using strata::nemochonk::iq::iq1s_grid;
using strata::nemochonk::iq::iq2s_grid;
using strata::nemochonk::iq::iq2xs_grid;
using strata::nemochonk::iq::iq2xxs_grid;
using strata::nemochonk::iq::iq3s_grid;
using strata::nemochonk::iq::iq3xxs_grid;
using strata::nemochonk::iq::kmask_iq2xs;
using strata::nemochonk::iq::ksigns_iq2xs;
using strata::nemochonk::iq::kvalues_iq4nl;
using strata::nemochonk::iq::kvalues_mxfp4x2;

constexpr float kIq1Delta = 0.125f;

inline float fp16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            const float v = static_cast<float>(mant) * (1.0f / static_cast<float>(1u << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float load_fp16(const uint8_t* p) noexcept {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return fp16_to_f32_scalar(h);
}

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

// Half of E8M0 (2^(e-128)), paired with doubled kvalues_mxfp4x2 table.
inline float e8m0_half_to_f32(uint8_t e) noexcept {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Half of UE4M3 (NVFP4 sub-block scale), paired with doubled kvalues_mxfp4x2 table.
inline float ue4m3_half_to_f32(uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                                 : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    return raw * 0.5f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline int round_clamp_i8(float v) noexcept {
    int iv = static_cast<int>(std::lrintf(v));
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return iv;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

// --- Runtime CPUID + OS XGETBV detection (pure baseline, no wide instructions) ---
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
inline void query_cpuid(int leaf, int subleaf, uint32_t out[4]) noexcept {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, leaf, subleaf);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(regs[i]);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t a = 0, b = 0, c = 0, d = 0;
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(subleaf));
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

inline uint64_t query_xcr0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t a = 0, d = 0;
    // xgetbv opcode 0x0f 0x01 0xd0 avoids requiring -mxsave at baseline compile flags.
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(a), "=d"(d) : "c"(0));
    return (static_cast<uint64_t>(d) << 32) | a;
#else
    return 0;
#endif
}

struct X86SimdCaps {
    bool avx2       = false;
    bool avxvnni    = false;
    bool avx512vnni = false;
};

X86SimdCaps detect_x86_caps() noexcept {
    X86SimdCaps caps{};
    uint32_t r[4] = {0, 0, 0, 0};
    query_cpuid(0, 0, r);
    const uint32_t max_leaf = r[0];
    if (max_leaf < 7) return caps;

    query_cpuid(1, 0, r);
    const bool has_osxsave = (r[2] & (1u << 27)) != 0;
    const bool has_avx     = (r[2] & (1u << 28)) != 0;
    const bool has_fma     = (r[2] & (1u << 12)) != 0;
    const bool has_f16c    = (r[2] & (1u << 29)) != 0;
    if (!has_osxsave || !has_avx || !has_fma || !has_f16c) return caps;

    const uint64_t xcr0 = query_xcr0();
    const bool os_ymm = (xcr0 & 0x6u) == 0x6u;
    if (!os_ymm) return caps;

    query_cpuid(7, 0, r);
    const bool has_avx2 = (r[1] & (1u << 5)) != 0;
    if (!has_avx2) return caps;
    caps.avx2 = true;

    const uint32_t max_subleaf7 = r[0];
    const bool os_zmm = (xcr0 & 0xE6u) == 0xE6u; // XMM + YMM + OPMASK + ZMM_Hi256 + Hi16_ZMM
    const bool has_avx512f    = (r[1] & (1u << 16)) != 0;
    const bool has_avx512dq   = (r[1] & (1u << 17)) != 0;
    const bool has_avx512bw   = (r[1] & (1u << 30)) != 0;
    const bool has_avx512vl   = (r[1] & (1u << 31)) != 0;
    const bool has_avx512vnni = (r[2] & (1u << 11)) != 0;
    caps.avx512vnni = os_zmm && has_avx512f && has_avx512dq && has_avx512bw && has_avx512vl && has_avx512vnni;

    // VEX AVX-VNNI (leaf 7.1 EAX[4]) is independent of EVEX AVX512-VNNI (e.g. Ice Lake-SP / Zen 4 have AVX512-VNNI without AVX-VNNI).
    if (max_subleaf7 >= 1) {
        query_cpuid(7, 1, r);
        caps.avxvnni = (r[0] & (1u << 4)) != 0;
    }
    return caps;
}

const X86SimdCaps& cached_x86_caps() noexcept {
    static const X86SimdCaps caps = detect_x86_caps();
    return caps;
}
#endif

// --- Scalar quantized dot products for a single row against a single token ---
float dot_row_f32(const uint8_t* w, const float* x, int K) noexcept {
    const auto* wf = reinterpret_cast<const float*>(w);
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) acc += wf[i] * x[i];
    return acc;
}

float dot_row_f16(const uint8_t* w, const float* x, int K) noexcept {
    const auto* wh = reinterpret_cast<const uint16_t*>(w);
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) acc += fp16_to_f32_scalar(wh[i]) * x[i];
    return acc;
}

float dot_row_bf16(const uint8_t* w, const float* x, int K) noexcept {
    const auto* wb = reinterpret_cast<const uint16_t*>(w);
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) acc += bf16_to_f32_scalar(wb[i]) * x[i];
    return acc;
}

float dot_row_q8_0(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 34;
        const float d = load_fp16(blk);
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(qs[j]) * a[b].qs[j];
        acc += d * a[b].d * static_cast<float>(isum);
    }
    return acc;
}

float dot_row_q4_0(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            const int x0 = static_cast<int>(qs[j] & 0xFu) - 8;
            const int x1 = static_cast<int>(qs[j] >> 4) - 8;
            isum += x0 * a[b].qs[j] + x1 * a[b].qs[j + 16];
        }
        acc += d * a[b].d * static_cast<float>(isum);
    }
    return acc;
}

float dot_row_q4_1(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 20;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const uint8_t* qs = blk + 4;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            const int x0 = static_cast<int>(qs[j] & 0xFu);
            const int x1 = static_cast<int>(qs[j] >> 4);
            isum += x0 * a[b].qs[j] + x1 * a[b].qs[j + 16];
        }
        acc += (d * static_cast<float>(isum) + m * static_cast<float>(a[b].s)) * a[b].d;
    }
    return acc;
}

float dot_row_q5_0(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 22;
        const float d = load_fp16(blk);
        const uint32_t qh = load_u32(blk + 2);
        const uint8_t* qs = blk + 6;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
            const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
            const int x0 = (static_cast<int>(qs[j] & 0xFu) | xh0) - 16;
            const int x1 = (static_cast<int>(qs[j] >> 4) | xh1) - 16;
            isum += x0 * a[b].qs[j] + x1 * a[b].qs[j + 16];
        }
        acc += d * a[b].d * static_cast<float>(isum);
    }
    return acc;
}

float dot_row_q5_1(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 24;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const uint32_t qh = load_u32(blk + 4);
        const uint8_t* qs = blk + 8;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
            const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
            const int x0 = static_cast<int>(qs[j] & 0xFu) | xh0;
            const int x1 = static_cast<int>(qs[j] >> 4) | xh1;
            isum += x0 * a[b].qs[j] + x1 * a[b].qs[j + 16];
        }
        acc += (d * static_cast<float>(isum) + m * static_cast<float>(a[b].s)) * a[b].d;
    }
    return acc;
}

float dot_row_q2_0(const uint8_t* w, const ActQ8_0Block* a, int nblk64) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nblk64; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const ActQ8_0Block& a0 = a[b * 2 + 0];
        const ActQ8_0Block& a1 = a[b * 2 + 1];
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>((qs[j >> 2] >> ((j & 3) * 2)) & 3u);
            s0 += q * a0.qs[j];
        }
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>((qs[8 + (j >> 2)] >> ((j & 3) * 2)) & 3u);
            s1 += q * a1.qs[j];
        }
        acc += d * (a0.d * static_cast<float>(s0 - a0.s) + a1.d * static_cast<float>(s1 - a1.s));
    }
    return acc;
}

float dot_row_mxfp4(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 17;
        const float d = e8m0_half_to_f32(blk[0]);
        const uint8_t* qs = blk + 1;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += static_cast<int32_t>(kvalues_mxfp4x2[qs[j] & 0xFu]) * a[b].qs[j] +
                    static_cast<int32_t>(kvalues_mxfp4x2[qs[j] >> 4]) * a[b].qs[j + 16];
        }
        acc += d * a[b].d * static_cast<float>(isum);
    }
    return acc;
}

float dot_row_nvfp4(const uint8_t* w, const ActQ8_0Block* a, int nblk64) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nblk64; ++b) {
        const uint8_t* blk = w + b * 36;
        const uint8_t* ds = blk;
        const uint8_t* qs = blk + 4;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_half_to_f32(ds[s]);
            const ActQ8_0Block& ab = a[b * 2 + (s >> 1)];
            const int8_t* aq = ab.qs + (s & 1) * 16;
            const uint8_t* q = qs + s * 8;
            int32_t isum = 0;
            for (int j = 0; j < 8; ++j) {
                isum += static_cast<int32_t>(kvalues_mxfp4x2[q[j] & 0xFu]) * aq[j] +
                        static_cast<int32_t>(kvalues_mxfp4x2[q[j] >> 4]) * aq[j + 8];
            }
            acc += d * ab.d * static_cast<float>(isum);
        }
    }
    return acc;
}

float dot_row_iq4_nl(const uint8_t* w, const ActQ8_0Block* a, int nb) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += static_cast<int32_t>(kvalues_iq4nl[qs[j] & 0xFu]) * a[b].qs[j] +
                    static_cast<int32_t>(kvalues_iq4nl[qs[j] >> 4]) * a[b].qs[j + 16];
        }
        acc += d * a[b].d * static_cast<float>(isum);
    }
    return acc;
}

float dot_row_q2_K(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        const float d = load_fp16(blk + 80);
        const float dmin = load_fp16(blk + 82);
        const int8_t* aq = a[sb].qs;
        int32_t sum_ms = 0;
        int32_t sum_ds = 0;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is];
                int32_t isum = 0;
                for (int l = 0; l < 16; ++l) {
                    isum += static_cast<int32_t>((q[l] >> shift) & 3u) * aq[l];
                }
                sum_ds += static_cast<int32_t>(sc & 0xFu) * isum;
                sum_ms += static_cast<int32_t>(sc >> 4) * a[sb].bsums[is];
                aq += 16;
                ++is;

                sc = scales[is];
                isum = 0;
                for (int l = 0; l < 16; ++l) {
                    isum += static_cast<int32_t>((q[l + 16] >> shift) & 3u) * aq[l];
                }
                sum_ds += static_cast<int32_t>(sc & 0xFu) * isum;
                sum_ms += static_cast<int32_t>(sc >> 4) * a[sb].bsums[is];
                aq += 16;
                ++is;
                shift += 2;
            }
            q += 32;
        }
        sumf += a[sb].d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
    }
    return sumf;
}

float dot_row_q3_K(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 110;
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32;
        uint32_t aux[4];
        std::memcpy(aux, blk + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = load_fp16(blk + 108);
        const int8_t* aq = a[sb].qs;
        int32_t sum_i = 0;
        uint8_t m = 1;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                int32_t isum = 0;
                for (int l = 0; l < 16; ++l) {
                    const int v = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    isum += v * aq[l];
                }
                sum_i += (static_cast<int32_t>(scales[is++]) - 32) * isum;
                aq += 16;

                isum = 0;
                for (int l = 0; l < 16; ++l) {
                    const int v = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    isum += v * aq[l];
                }
                sum_i += (static_cast<int32_t>(scales[is++]) - 32) * isum;
                aq += 16;
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
            q += 32;
        }
        sumf += a[sb].d * d_all * static_cast<float>(sum_i);
    }
    return sumf;
}

float dot_row_q4_K(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 144;
        const float d = load_fp16(blk);
        const float dmin = load_fp16(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        const int8_t* aq = a[sb].qs;
        int32_t sum_ds = 0, sum_ms = 0;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1 = 0, m1 = 0, s2 = 0, m2 = 0;
            get_scale_min_k4(is + 0, sc, s1, m1);
            get_scale_min_k4(is + 1, sc, s2, m2);
            int32_t i1 = 0, i2 = 0;
            for (int l = 0; l < 32; ++l) {
                i1 += static_cast<int32_t>(q[l] & 0xFu) * aq[l];
                i2 += static_cast<int32_t>(q[l] >> 4) * aq[l + 32];
            }
            sum_ds += static_cast<int32_t>(s1) * i1 + static_cast<int32_t>(s2) * i2;
            const int32_t b1 = a[sb].bsums[is * 2 + 0] + a[sb].bsums[is * 2 + 1];
            const int32_t b2 = a[sb].bsums[is * 2 + 2] + a[sb].bsums[is * 2 + 3];
            sum_ms += static_cast<int32_t>(m1) * b1 + static_cast<int32_t>(m2) * b2;
            q += 32; aq += 64; is += 2;
        }
        sumf += a[sb].d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
    }
    return sumf;
}

float dot_row_q5_K(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 176;
        const float d = load_fp16(blk);
        const float dmin = load_fp16(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const int8_t* aq = a[sb].qs;
        int32_t sum_ds = 0, sum_ms = 0;
        uint8_t u1 = 1, u2 = 2;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1 = 0, m1 = 0, s2 = 0, m2 = 0;
            get_scale_min_k4(is + 0, sc, s1, m1);
            get_scale_min_k4(is + 1, sc, s2, m2);
            int32_t i1 = 0, i2 = 0;
            for (int l = 0; l < 32; ++l) {
                const int w1 = static_cast<int>(ql[l] & 0xFu) + ((qh[l] & u1) ? 16 : 0);
                const int w2 = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                i1 += w1 * aq[l];
                i2 += w2 * aq[l + 32];
            }
            sum_ds += static_cast<int32_t>(s1) * i1 + static_cast<int32_t>(s2) * i2;
            const int32_t b1 = a[sb].bsums[is * 2 + 0] + a[sb].bsums[is * 2 + 1];
            const int32_t b2 = a[sb].bsums[is * 2 + 2] + a[sb].bsums[is * 2 + 3];
            sum_ms += static_cast<int32_t>(m1) * b1 + static_cast<int32_t>(m2) * b2;
            ql += 32; aq += 64; is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
        sumf += a[sb].d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
    }
    return sumf;
}

float dot_row_q6_K(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = load_fp16(blk + 208);
        const int8_t* aq = a[sb].qs;
        int32_t sum_i = 0;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                sum_i += sc[is + 0] * (q1 * aq[l +  0]) +
                         sc[is + 2] * (q2 * aq[l + 32]) +
                         sc[is + 4] * (q3 * aq[l + 64]) +
                         sc[is + 6] * (q4 * aq[l + 96]);
            }
            aq += 128; ql += 64; qh += 32; sc += 8;
        }
        sumf += a[sb].d * d * static_cast<float>(sum_i);
    }
    return sumf;
}

float dot_row_iq2_xxs(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 66;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux[2];
            std::memcpy(aux, qs + ib32 * 8, 8);
            const auto* aux8 = reinterpret_cast<const uint8_t*>(aux);
            const float db = d * (0.5f + static_cast<float>(aux[1] >> 28)) * 0.25f;
            int32_t isum = 0;
            for (int l = 0; l < 4; ++l) {
                const auto* g = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    const int v = static_cast<int>(g[j]) * ((signs & kmask_iq2xs[j]) ? -1 : 1);
                    isum += v * aq[l * 8 + j];
                }
            }
            sb_acc += db * static_cast<float>(isum);
            aq += 32;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq2_xs(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 74;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* sc = blk + 66;
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib32] & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib32] >> 4)) * 0.25f;
            int32_t i0 = 0, i1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = load_u16(qs + (4 * ib32 + l) * 2);
                const auto* g = reinterpret_cast<const uint8_t*>(iq2xs_grid + (qv & 511u));
                const uint8_t signs = ksigns_iq2xs[qv >> 9];
                int32_t& dst = (l < 2) ? i0 : i1;
                for (int j = 0; j < 8; ++j) {
                    const int v = static_cast<int>(g[j]) * ((signs & kmask_iq2xs[j]) ? -1 : 1);
                    dst += v * aq[l * 8 + j];
                }
            }
            sb_acc += db0 * static_cast<float>(i0) + db1 * static_cast<float>(i1);
            aq += 32;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq2_s(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 82;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* signs = blk + 34;
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib32] & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib32] >> 4)) * 0.25f;
            int32_t i0 = 0, i1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                const auto* g = reinterpret_cast<const uint8_t*>(iq2s_grid + idx);
                int32_t& dst = (l < 2) ? i0 : i1;
                for (int j = 0; j < 8; ++j) {
                    const int v = static_cast<int>(g[j]) * ((signs[l] & kmask_iq2xs[j]) ? -1 : 1);
                    dst += v * aq[l * 8 + j];
                }
            }
            sb_acc += db0 * static_cast<float>(i0) + db1 * static_cast<float>(i1);
            qs += 4; signs += 4; aq += 32;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq3_xxs(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 98;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 2 + 64;
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux = load_u32(ss + 4 * ib32);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            int32_t isum = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const auto* g1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
                const auto* g2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    isum += static_cast<int>(g1[j]) * ((signs & kmask_iq2xs[j]) ? -1 : 1) * aq[l * 8 + j];
                    isum += static_cast<int>(g2[j]) * ((signs & kmask_iq2xs[j + 4]) ? -1 : 1) * aq[l * 8 + j + 4];
                }
            }
            sb_acc += db * static_cast<float>(isum);
            qs += 8; aq += 32;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq3_s(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 110;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* sc = blk + 106;
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const uint8_t sbyte = sc[ib32 / 2];
            const float db1 = d * static_cast<float>(1 + 2 * (sbyte & 0xFu));
            const float db2 = d * static_cast<float>(1 + 2 * (sbyte >> 4));
            for (int half = 0; half < 2; ++half) {
                const float db = (half == 0) ? db1 : db2;
                const uint8_t qhb = qh[half];
                int32_t isum = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
                    const uint32_t idx2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
                    const auto* g1 = reinterpret_cast<const uint8_t*>(iq3s_grid + idx1);
                    const auto* g2 = reinterpret_cast<const uint8_t*>(iq3s_grid + idx2);
                    for (int j = 0; j < 4; ++j) {
                        isum += static_cast<int>(g1[j]) * ((signs[l] & kmask_iq2xs[j]) ? -1 : 1) * aq[l * 8 + j];
                        isum += static_cast<int>(g2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1 : 1) * aq[l * 8 + j + 4];
                    }
                }
                sb_acc += db * static_cast<float>(isum);
                qs += 8; signs += 4; aq += 32;
            }
            qh += 2;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq1_s(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 50;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qhp = blk + 34;
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qhv = load_u16(qhp + ib * 2);
            const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
            const float delta = (qhv & 0x8000u) ? -kIq1Delta : kIq1Delta;
            int32_t isum = 0;
            int32_t asum = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = qs[l] | (((qhv >> (3 * l)) & 7u) << 8);
                const auto* g = reinterpret_cast<const int8_t*>(iq1s_grid + idx);
                for (int j = 0; j < 8; ++j) {
                    const int av = aq[l * 8 + j];
                    isum += static_cast<int>(g[j]) * av;
                    asum += av;
                }
            }
            sb_acc += dl * (static_cast<float>(isum) + delta * static_cast<float>(asum));
            qs += 4; aq += 32;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq1_m(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 56;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        uint16_t sc[4];
        for (int k = 0; k < 4; ++k) sc[k] = load_u16(blk + 48 + k * 2);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = fp16_to_f32_scalar(d_bits);
        const int8_t* aq = a[sb].qs;
        float sb_acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1);
            const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1);
            const uint32_t idx[4] = {
                static_cast<uint32_t>(qs[0]) | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u),
                static_cast<uint32_t>(qs[1]) | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u),
                static_cast<uint32_t>(qs[2]) | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u),
                static_cast<uint32_t>(qs[3]) | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u),
            };
            const float delta[4] = {
                (qh[0] & 0x08u) ? -kIq1Delta : kIq1Delta,
                (qh[0] & 0x80u) ? -kIq1Delta : kIq1Delta,
                (qh[1] & 0x08u) ? -kIq1Delta : kIq1Delta,
                (qh[1] & 0x80u) ? -kIq1Delta : kIq1Delta,
            };
            for (int l = 0; l < 4; ++l) {
                const auto* g = reinterpret_cast<const int8_t*>(iq1s_grid + idx[l]);
                int32_t isum = 0, asum = 0;
                for (int j = 0; j < 8; ++j) {
                    const int av = aq[l * 8 + j];
                    isum += static_cast<int>(g[j]) * av;
                    asum += av;
                }
                const float dl = (l < 2) ? dl1 : dl2;
                sb_acc += dl * (static_cast<float>(isum) + delta[l] * static_cast<float>(asum));
            }
            qs += 4; qh += 2; aq += 32;
        }
        sumf += a[sb].d * sb_acc;
    }
    return sumf;
}

float dot_row_iq4_xs(const uint8_t* w, const ActQ8_KBlock* a, int nsb) noexcept {
    float sumf = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 136;
        const float d = load_fp16(blk);
        const uint16_t sh = load_u16(blk + 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        const int8_t* aq = a[sb].qs;
        int32_t sum_i = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0xFu) |
                                            (((sh >> (2 * ib)) & 3u) << 4));
            int32_t isum = 0;
            for (int j = 0; j < 16; ++j) {
                isum += static_cast<int>(kvalues_iq4nl[qs[j] & 0xFu]) * aq[j] +
                        static_cast<int>(kvalues_iq4nl[qs[j] >> 4]) * aq[j + 16];
            }
            sum_i += (ls - 32) * isum;
            qs += 16; aq += 32;
        }
        sumf += a[sb].d * d * static_cast<float>(sum_i);
    }
    return sumf;
}

float dot_one_scalar(int qtype, const uint8_t* w, int K,
                     const CpuFfnActBuf& act, int t) noexcept {
    switch (qtype) {
        case kQTypeF32:     return dot_row_f32(w, act.f32 + static_cast<size_t>(t) * K, K);
        case kQTypeF16:     return dot_row_f16(w, act.f32 + static_cast<size_t>(t) * K, K);
        case kQTypeBF16:    return dot_row_bf16(w, act.f32 + static_cast<size_t>(t) * K, K);
        case kQTypeQ8_0:    return dot_row_q8_0(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeQ4_0:    return dot_row_q4_0(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeQ4_1:    return dot_row_q4_1(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeQ5_0:    return dot_row_q5_0(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeQ5_1:    return dot_row_q5_1(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeQ2_0:    return dot_row_q2_0(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 64);
        case kQTypeMXFP4:   return dot_row_mxfp4(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeNVFP4:   return dot_row_nvfp4(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 64);
        case kQTypeIQ4_NL:  return dot_row_iq4_nl(w, &act.q80[static_cast<size_t>(t) * (K / 32)], K / 32);
        case kQTypeQ2_K:    return dot_row_q2_K(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeQ3_K:    return dot_row_q3_K(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeQ4_K:    return dot_row_q4_K(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeQ5_K:    return dot_row_q5_K(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeQ6_K:    return dot_row_q6_K(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ2_XXS: return dot_row_iq2_xxs(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ2_XS:  return dot_row_iq2_xs(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ2_S:   return dot_row_iq2_s(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ3_XXS: return dot_row_iq3_xxs(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ3_S:   return dot_row_iq3_s(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ1_S:   return dot_row_iq1_s(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ1_M:   return dot_row_iq1_m(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        case kQTypeIQ4_XS:  return dot_row_iq4_xs(w, &act.q8k[static_cast<size_t>(t) * (K / 256)], K / 256);
        default:            return 0.0f;
    }
}

void dequant_kv_vec(int kv_qtype, const uint8_t* src, float* dst, int dim) noexcept {
    switch (kv_qtype) {
        case kQTypeF32:
            std::memcpy(dst, src, static_cast<size_t>(dim) * 4);
            break;
        case kQTypeF16:
            for (int i = 0; i < dim; ++i) dst[i] = load_fp16(src + i * 2);
            break;
        case kQTypeBF16:
            for (int i = 0; i < dim; ++i) dst[i] = bf16_to_f32_scalar(load_u16(src + i * 2));
            break;
        case kQTypeQ8_0:
            for (int b = 0; b < dim / 32; ++b) {
                const uint8_t* blk = src + b * 34;
                const float d = load_fp16(blk);
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = static_cast<float>(qs[j]) * d;
            }
            break;
        case kQTypeQ4_0:
            for (int b = 0; b < dim / 32; ++b) {
                const uint8_t* blk = src + b * 18;
                const float d = load_fp16(blk);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = static_cast<float>(static_cast<int>(qs[j] & 0xFu) - 8) * d;
                    dst[b * 32 + j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                }
            }
            break;
        case kQTypeQ4_1:
            for (int b = 0; b < dim / 32; ++b) {
                const uint8_t* blk = src + b * 20;
                const float d = load_fp16(blk);
                const float m = load_fp16(blk + 2);
                const uint8_t* qs = blk + 4;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = static_cast<float>(qs[j] & 0xFu) * d + m;
                    dst[b * 32 + j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
                }
            }
            break;
        case kQTypeQ5_0:
            for (int b = 0; b < dim / 32; ++b) {
                const uint8_t* blk = src + b * 22;
                const float d = load_fp16(blk);
                const uint32_t qh = load_u32(blk + 2);
                const uint8_t* qs = blk + 6;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    dst[b * 32 + j]      = static_cast<float>((static_cast<int>(qs[j] & 0xFu) | xh0) - 16) * d;
                    dst[b * 32 + j + 16] = static_cast<float>((static_cast<int>(qs[j] >> 4) | xh1) - 16) * d;
                }
            }
            break;
        default:
            for (int i = 0; i < dim; ++i) dst[i] = 0.0f;
            break;
    }
}

CpuSimdLevel resolve_simd(CpuSimdLevel req) noexcept {
    if (req == CpuSimdLevel::Auto) return cpu_ffn_detect_simd();
    if (req == CpuSimdLevel::Avx512Vnni) {
        if (cpu_ffn_has_simd(CpuSimdLevel::Avx512Vnni)) return CpuSimdLevel::Avx512Vnni;
        if (cpu_ffn_has_simd(CpuSimdLevel::AvxVnni))    return CpuSimdLevel::AvxVnni;
        return cpu_ffn_has_simd(CpuSimdLevel::Avx2) ? CpuSimdLevel::Avx2 : CpuSimdLevel::Base;
    }
    if (req == CpuSimdLevel::AvxVnni) {
        if (cpu_ffn_has_simd(CpuSimdLevel::AvxVnni)) return CpuSimdLevel::AvxVnni;
        return cpu_ffn_has_simd(CpuSimdLevel::Avx2) ? CpuSimdLevel::Avx2 : CpuSimdLevel::Base;
    }
    if (req == CpuSimdLevel::Avx2) {
        return cpu_ffn_has_simd(CpuSimdLevel::Avx2) ? CpuSimdLevel::Avx2 : CpuSimdLevel::Base;
    }
    return CpuSimdLevel::Base;
}

} // namespace

// --- Public geometry & metadata helpers ---
bool cpu_ffn_block_geometry(int qtype, int& out_elems, int& out_bytes) noexcept {
    switch (qtype) {
        case kQTypeF32:     out_elems = 1;   out_bytes = 4;   return true;
        case kQTypeF16:     out_elems = 1;   out_bytes = 2;   return true;
        case kQTypeBF16:    out_elems = 1;   out_bytes = 2;   return true;
        case kQTypeQ4_0:    out_elems = 32;  out_bytes = 18;  return true;
        case kQTypeQ4_1:    out_elems = 32;  out_bytes = 20;  return true;
        case kQTypeQ5_0:    out_elems = 32;  out_bytes = 22;  return true;
        case kQTypeQ5_1:    out_elems = 32;  out_bytes = 24;  return true;
        case kQTypeQ8_0:    out_elems = 32;  out_bytes = 34;  return true;
        case kQTypeQ2_0:    out_elems = 64;  out_bytes = 18;  return true;
        case kQTypeMXFP4:   out_elems = 32;  out_bytes = 17;  return true;
        case kQTypeNVFP4:   out_elems = 64;  out_bytes = 36;  return true;
        case kQTypeIQ4_NL:  out_elems = 32;  out_bytes = 18;  return true;
        case kQTypeQ2_K:    out_elems = 256; out_bytes = 84;  return true;
        case kQTypeQ3_K:    out_elems = 256; out_bytes = 110; return true;
        case kQTypeQ4_K:    out_elems = 256; out_bytes = 144; return true;
        case kQTypeQ5_K:    out_elems = 256; out_bytes = 176; return true;
        case kQTypeQ6_K:    out_elems = 256; out_bytes = 210; return true;
        case kQTypeIQ2_XXS: out_elems = 256; out_bytes = 66;  return true;
        case kQTypeIQ2_XS:  out_elems = 256; out_bytes = 74;  return true;
        case kQTypeIQ2_S:   out_elems = 256; out_bytes = 82;  return true;
        case kQTypeIQ3_XXS: out_elems = 256; out_bytes = 98;  return true;
        case kQTypeIQ3_S:   out_elems = 256; out_bytes = 110; return true;
        case kQTypeIQ1_S:   out_elems = 256; out_bytes = 50;  return true;
        case kQTypeIQ1_M:   out_elems = 256; out_bytes = 56;  return true;
        case kQTypeIQ4_XS:  out_elems = 256; out_bytes = 136; return true;
        default:            out_elems = 0;   out_bytes = 0;   return false;
    }
}

size_t cpu_ffn_row_bytes(int qtype, int64_t cols) noexcept {
    int elems = 0, bpb = 0;
    if (!cpu_ffn_block_geometry(qtype, elems, bpb) || cols < 0 || (cols % elems) != 0) return 0;
    return static_cast<size_t>(cols / elems) * static_cast<size_t>(bpb);
}

bool cpu_ffn_supported_qtype(int qtype) noexcept {
    int e = 0, b = 0;
    return cpu_ffn_block_geometry(qtype, e, b);
}

bool cpu_ffn_uses_q80(int qtype) noexcept {
    switch (qtype) {
        case kQTypeQ4_0: case kQTypeQ4_1: case kQTypeQ5_0: case kQTypeQ5_1:
        case kQTypeQ8_0: case kQTypeQ2_0: case kQTypeMXFP4: case kQTypeNVFP4:
        case kQTypeIQ4_NL:
            return true;
        default:
            return false;
    }
}

bool cpu_ffn_uses_q8k(int qtype) noexcept {
    switch (qtype) {
        case kQTypeQ2_K: case kQTypeQ3_K: case kQTypeQ4_K: case kQTypeQ5_K: case kQTypeQ6_K:
        case kQTypeIQ2_XXS: case kQTypeIQ2_XS: case kQTypeIQ2_S:
        case kQTypeIQ3_XXS: case kQTypeIQ3_S:
        case kQTypeIQ1_S: case kQTypeIQ1_M: case kQTypeIQ4_XS:
            return true;
        default:
            return false;
    }
}

const char* cpu_ffn_qtype_name(int qtype) noexcept {
    switch (qtype) {
        case kQTypeF32:     return "f32";
        case kQTypeF16:     return "f16";
        case kQTypeQ4_0:    return "q4_0";
        case kQTypeQ4_1:    return "q4_1";
        case kQTypeQ5_0:    return "q5_0";
        case kQTypeQ5_1:    return "q5_1";
        case kQTypeQ8_0:    return "q8_0";
        case kQTypeQ2_K:    return "q2_K";
        case kQTypeQ3_K:    return "q3_K";
        case kQTypeQ4_K:    return "q4_K";
        case kQTypeQ5_K:    return "q5_K";
        case kQTypeQ6_K:    return "q6_K";
        case kQTypeIQ2_XXS: return "iq2_xxs";
        case kQTypeIQ2_XS:  return "iq2_xs";
        case kQTypeIQ3_XXS: return "iq3_xxs";
        case kQTypeIQ1_S:   return "iq1_s";
        case kQTypeIQ4_NL:  return "iq4_nl";
        case kQTypeIQ3_S:   return "iq3_s";
        case kQTypeIQ2_S:   return "iq2_s";
        case kQTypeIQ4_XS:  return "iq4_xs";
        case kQTypeIQ1_M:   return "iq1_m";
        case kQTypeBF16:    return "bf16";
        case kQTypeMXFP4:   return "mxfp4";
        case kQTypeNVFP4:   return "nvfp4";
        case kQTypeQ2_0:    return "q2_0";
        default:            return "unknown";
    }
}

bool cpu_ffn_has_simd(CpuSimdLevel level) noexcept {
    switch (level) {
        case CpuSimdLevel::Auto:
        case CpuSimdLevel::Base:
            return true;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        case CpuSimdLevel::Avx2:       return cached_x86_caps().avx2;
        case CpuSimdLevel::AvxVnni:    return cached_x86_caps().avxvnni;
        case CpuSimdLevel::Avx512Vnni: return cached_x86_caps().avx512vnni;
#endif
        default:
            return false;
    }
}

CpuSimdLevel cpu_ffn_detect_simd() noexcept {
    if (cpu_ffn_has_simd(CpuSimdLevel::Avx512Vnni)) return CpuSimdLevel::Avx512Vnni;
    if (cpu_ffn_has_simd(CpuSimdLevel::AvxVnni))    return CpuSimdLevel::AvxVnni;
    if (cpu_ffn_has_simd(CpuSimdLevel::Avx2))       return CpuSimdLevel::Avx2;
    return CpuSimdLevel::Base;
}

const char* cpu_ffn_simd_name(CpuSimdLevel level) noexcept {
    switch (level) {
        case CpuSimdLevel::Avx512Vnni: return "avx512vnni";
        case CpuSimdLevel::AvxVnni:    return "avxvnni";
        case CpuSimdLevel::Avx2:       return "avx2";
        case CpuSimdLevel::Base:       return "base";
        default:                       return "auto";
    }
}

// --- Baseline scalar hooks ---
namespace detail {

void quantize_acts_base(const float* x_f32, int T, int K,
                        bool need_q80, bool need_q8k, CpuFfnActBuf& out) {
    out.T = T;
    out.K = K;
    out.f32 = x_f32;
    out.has_q80 = need_q80 && (K % 32 == 0);
    out.has_q8k = need_q8k && (K % 256 == 0);

    if (out.has_q80) {
        const int nb = K / 32;
        out.q80.resize(static_cast<size_t>(T) * nb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_0Block* dst = out.q80.data() + static_cast<size_t>(t) * nb;
            for (int b = 0; b < nb; ++b) {
                const float* xb = xt + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float av = std::fabs(xb[j]);
                    if (av > amax) amax = av;
                }
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                dst[b].d = d;
                int32_t s0 = 0, s1 = 0;
                for (int j = 0; j < 16; ++j) {
                    const int q = round_clamp_i8(xb[j] * id);
                    dst[b].qs[j] = static_cast<int8_t>(q);
                    s0 += q;
                }
                for (int j = 16; j < 32; ++j) {
                    const int q = round_clamp_i8(xb[j] * id);
                    dst[b].qs[j] = static_cast<int8_t>(q);
                    s1 += q;
                }
                dst[b].s16[0] = static_cast<int16_t>(s0);
                dst[b].s16[1] = static_cast<int16_t>(s1);
                dst[b].s = s0 + s1;
            }
        }
    }
    if (out.has_q8k) {
        const int nsb = K / 256;
        out.q8k.resize(static_cast<size_t>(T) * nsb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_KBlock* dst = out.q8k.data() + static_cast<size_t>(t) * nsb;
            for (int sb = 0; sb < nsb; ++sb) {
                const float* xb = xt + sb * 256;
                float amax = 0.0f;
                for (int j = 0; j < 256; ++j) {
                    const float av = std::fabs(xb[j]);
                    if (av > amax) amax = av;
                }
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                dst[sb].d = d;
                for (int g = 0; g < 16; ++g) {
                    int32_t bs = 0;
                    for (int j = 0; j < 16; ++j) {
                        const int q = round_clamp_i8(xb[g * 16 + j] * id);
                        dst[sb].qs[g * 16 + j] = static_cast<int8_t>(q);
                        bs += q;
                    }
                    dst[sb].bsums[g] = static_cast<int16_t>(bs);
                }
            }
        }
    }
}

bool dot_rows_tile_base(int qtype, const void* w_data, size_t w_row_bytes,
                        int n_in, int r0, int r1,
                        const CpuFfnActBuf& act, int t0, int nt,
                        float* out, int out_stride) {
    if (!cpu_ffn_supported_qtype(qtype)) return false;
    const auto* wb = static_cast<const uint8_t*>(w_data);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wrow = wb + static_cast<size_t>(r) * w_row_bytes;
        for (int ti = 0; ti < nt; ++ti) {
            out[static_cast<size_t>(ti) * out_stride + r] =
                dot_one_scalar(qtype, wrow, n_in, act, t0 + ti);
        }
    }
    return true;
}

} // namespace detail

// --- Public dispatch API ---
void cpu_ffn_quantize_acts(const float* x_f32, int T, int K,
                           bool need_q80, bool need_q8k,
                           CpuFfnActBuf& out,
                           CpuSimdLevel simd_override) {
    const CpuSimdLevel level = resolve_simd(simd_override);
    if (level == CpuSimdLevel::Avx512Vnni &&
        detail::quantize_acts_avx512(x_f32, T, K, need_q80, need_q8k, out)) {
        return;
    }
    if (level >= CpuSimdLevel::Avx2 &&
        detail::quantize_acts_avx2(x_f32, T, K, need_q80, need_q8k, out)) {
        return;
    }
    detail::quantize_acts_base(x_f32, T, K, need_q80, need_q8k, out);
}

void cpu_ffn_dot_rows_tile(int qtype, const void* w_data, size_t w_row_bytes,
                           int n_in, int r0, int r1,
                           const CpuFfnActBuf& act, int t0, int nt,
                           float* out, int out_stride,
                           CpuSimdLevel simd_override) {
    if (r0 >= r1 || nt <= 0) return;
    const CpuSimdLevel level = resolve_simd(simd_override);
    if (level == CpuSimdLevel::Avx512Vnni &&
        detail::dot_rows_tile_avx512(qtype, w_data, w_row_bytes, n_in, r0, r1, act, t0, nt, out, out_stride)) {
        return;
    }
    if (level >= CpuSimdLevel::AvxVnni && cpu_ffn_has_simd(CpuSimdLevel::AvxVnni) &&
        detail::dot_rows_tile_avxvnni(qtype, w_data, w_row_bytes, n_in, r0, r1, act, t0, nt, out, out_stride)) {
        return;
    }
    if (level >= CpuSimdLevel::Avx2 && cpu_ffn_has_simd(CpuSimdLevel::Avx2) &&
        detail::dot_rows_tile_avx2(qtype, w_data, w_row_bytes, n_in, r0, r1, act, t0, nt, out, out_stride)) {
        return;
    }
    detail::dot_rows_tile_base(qtype, w_data, w_row_bytes, n_in, r0, r1, act, t0, nt, out, out_stride);
}

void cpu_ffn_prepare_x(const CpuFfnSliceParams& p, CpuFfnActBuf& x_act_out) {
    const bool need_q80 = cpu_ffn_uses_q80(p.gate.qtype) || cpu_ffn_uses_q80(p.up.qtype);
    const bool need_q8k = cpu_ffn_uses_q8k(p.gate.qtype) || cpu_ffn_uses_q8k(p.up.qtype);
    cpu_ffn_quantize_acts(p.x_f32, p.T, p.n_embd, need_q80, need_q8k, x_act_out, p.simd_override);
}

void cpu_ffn_slice_worker(const CpuFfnSliceParams& p, int worker_id, int n_workers) {
    if (p.T <= 0 || p.c_groups <= 0 || !p.x_f32 || !p.act_mid || !p.y_cpu) return;
    if (n_workers <= 0) n_workers = 1;
    const int n_ff_host = p.c_groups * p.group_dim;
    const size_t g_rb = p.gate.row_bytes ? p.gate.row_bytes : cpu_ffn_row_bytes(p.gate.qtype, p.n_embd);
    const size_t u_rb = p.up.row_bytes ? p.up.row_bytes : cpu_ffn_row_bytes(p.up.qtype, p.n_embd);
    const size_t d_rb = p.down.row_bytes ? p.down.row_bytes : cpu_ffn_row_bytes(p.down.qtype, n_ff_host);
    if (g_rb == 0 || u_rb == 0 || d_rb == 0) return;

    // Use caller-provided pre-quantized X if available, else quantize locally into reusable worker scratch.
    thread_local CpuFfnActBuf local_x;
    const CpuFfnActBuf* x_act = p.x_act;
    if (!x_act || x_act->T != p.T || x_act->K != p.n_embd) {
        cpu_ffn_prepare_x(p, local_x);
        x_act = &local_x;
    }

    const bool need_d_q80 = cpu_ffn_uses_q80(p.down.qtype);
    const bool need_d_q8k = cpu_ffn_uses_q8k(p.down.qtype);
    // When caller provides a pre-allocated shared p.a_act with f32 == nullptr and group_dim == 256,
    // shard Phase 1 on 256-elem group boundaries so every worker quantizes its own L1-hot slice
    // directly into p.a_act BEFORE the single barrier (eliminating N_workers x redundant quantization!).
    const bool parallel_quant_a =
        (p.a_act != nullptr && p.a_act->f32 == nullptr &&
         p.a_act->T == p.T && p.a_act->K == n_ff_host &&
         p.group_dim == 256 &&
         (!need_d_q80 || (p.a_act->has_q80 && p.a_act->q80.size() >= static_cast<size_t>(p.T) * (n_ff_host / 32))) &&
         (!need_d_q8k || (p.a_act->has_q8k && p.a_act->q8k.size() >= static_cast<size_t>(p.T) * (n_ff_host / 256))));

    int gu_r0 = 0;
    int gu_r1 = 0;
    if (parallel_quant_a) {
        const int g0 = (p.c_groups * worker_id) / n_workers;
        const int g1 = (p.c_groups * (worker_id + 1)) / n_workers;
        gu_r0 = g0 * 256;
        gu_r1 = g1 * 256;
    } else {
        gu_r0 = static_cast<int>((static_cast<int64_t>(n_ff_host) * worker_id) / n_workers);
        gu_r1 = static_cast<int>((static_cast<int64_t>(n_ff_host) * (worker_id + 1)) / n_workers);
    }
    const int gu_rows = gu_r1 - gu_r0;

    if (gu_rows > 0) {
        thread_local std::vector<float> tmp_g;
        thread_local std::vector<float> tmp_u;
        const size_t need_tmp = static_cast<size_t>(kCpuFfnTileT) * static_cast<size_t>(n_ff_host);
        if (tmp_g.size() < need_tmp) tmp_g.resize(need_tmp);
        if (tmp_u.size() < need_tmp) tmp_u.resize(need_tmp);

        const int nb32_all = n_ff_host / 32;
        const int nsb_all  = n_ff_host / 256;
        const int sb_lo    = gu_r0 / 256;
        const int sb_hi    = gu_r1 / 256;
        const float g_scale = (p.gate.qtype == kQTypeNVFP4) ? p.gate.nvfp4_scale : 1.0f;
        const float u_scale = (p.up.qtype   == kQTypeNVFP4) ? p.up.nvfp4_scale   : 1.0f;

        for (int t0 = 0; t0 < p.T; t0 += kCpuFfnTileT) {
            const int nt = std::min(kCpuFfnTileT, p.T - t0);
            cpu_ffn_dot_rows_tile(p.gate.qtype, p.gate.data, g_rb, p.n_embd,
                                  gu_r0, gu_r1, *x_act, t0, nt, tmp_g.data(), n_ff_host, p.simd_override);
            cpu_ffn_dot_rows_tile(p.up.qtype, p.up.data, u_rb, p.n_embd,
                                  gu_r0, gu_r1, *x_act, t0, nt, tmp_u.data(), n_ff_host, p.simd_override);
            for (int ti = 0; ti < nt; ++ti) {
                const int tok = t0 + ti;
                float* mid_row = p.act_mid + static_cast<size_t>(tok) * n_ff_host;
                const float* gr = tmp_g.data() + static_cast<size_t>(ti) * n_ff_host;
                const float* ur = tmp_u.data() + static_cast<size_t>(ti) * n_ff_host;
                for (int r = gu_r0; r < gu_r1; ++r) {
                    mid_row[r] = silu_f32(gr[r] * g_scale) * (ur[r] * u_scale);
                }
                if (parallel_quant_a) {
                    if (need_d_q80) {
                        ActQ8_0Block* dst = p.a_act->q80.data() + static_cast<size_t>(tok) * nb32_all;
                        for (int b = sb_lo * 8; b < sb_hi * 8; ++b) {
                            const float* xb = mid_row + b * 32;
                            float amax = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                const float av = std::fabs(xb[j]);
                                if (av > amax) amax = av;
                            }
                            const float d = amax / 127.0f;
                            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                            dst[b].d = d;
                            int32_t s0 = 0, s1 = 0;
                            for (int j = 0; j < 16; ++j) {
                                const int q = round_clamp_i8(xb[j] * id);
                                dst[b].qs[j] = static_cast<int8_t>(q);
                                s0 += q;
                            }
                            for (int j = 16; j < 32; ++j) {
                                const int q = round_clamp_i8(xb[j] * id);
                                dst[b].qs[j] = static_cast<int8_t>(q);
                                s1 += q;
                            }
                            dst[b].s16[0] = static_cast<int16_t>(s0);
                            dst[b].s16[1] = static_cast<int16_t>(s1);
                            dst[b].s = s0 + s1;
                        }
                    }
                    if (need_d_q8k) {
                        ActQ8_KBlock* dst = p.a_act->q8k.data() + static_cast<size_t>(tok) * nsb_all;
                        for (int sb = sb_lo; sb < sb_hi; ++sb) {
                            const float* xb = mid_row + sb * 256;
                            float amax = 0.0f;
                            for (int j = 0; j < 256; ++j) {
                                const float av = std::fabs(xb[j]);
                                if (av > amax) amax = av;
                            }
                            const float d = amax / 127.0f;
                            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                            dst[sb].d = d;
                            for (int g = 0; g < 16; ++g) {
                                int32_t bs = 0;
                                for (int j = 0; j < 16; ++j) {
                                    const int q = round_clamp_i8(xb[g * 16 + j] * id);
                                    dst[sb].qs[g * 16 + j] = static_cast<int8_t>(q);
                                    bs += q;
                                }
                                dst[sb].bsums[g] = static_cast<int16_t>(bs);
                            }
                        }
                    }
                }
            }
        }
    }

    // Single barrier between (gate/up + SiLU [+ parallel act_mid quant]) and down!
    if (p.barrier_fn && n_workers > 1) {
        p.barrier_fn(p.barrier_ctx, 0);
    }

    // Phase 2: shard down rows [0, n_embd) across workers; reuse caller/parallel a_act or quantize locally.
    thread_local CpuFfnActBuf local_a;
    CpuFfnActBuf f32_view;
    const CpuFfnActBuf* a_act = p.a_act;
    if (parallel_quant_a) {
        if (!need_d_q80 && !need_d_q8k) {
            f32_view.T = p.T;
            f32_view.K = n_ff_host;
            f32_view.f32 = p.act_mid;
            a_act = &f32_view;
        }
    } else if (!a_act || a_act->T != p.T || a_act->K != n_ff_host ||
               (need_d_q80 && !a_act->has_q80) || (need_d_q8k && !a_act->has_q8k)) {
        cpu_ffn_quantize_acts(p.act_mid, p.T, n_ff_host, need_d_q80, need_d_q8k, local_a, p.simd_override);
        a_act = &local_a;
    }

    const int d_r0 = static_cast<int>((static_cast<int64_t>(p.n_embd) * worker_id) / n_workers);
    const int d_r1 = static_cast<int>((static_cast<int64_t>(p.n_embd) * (worker_id + 1)) / n_workers);
    const float d_scale = (p.down.qtype == kQTypeNVFP4) ? p.down.nvfp4_scale : 1.0f;
    if (d_r0 < d_r1) {
        if (!p.accumulate_y) {
            for (int t0 = 0; t0 < p.T; t0 += kCpuFfnTileT) {
                const int nt = std::min(kCpuFfnTileT, p.T - t0);
                cpu_ffn_dot_rows_tile(p.down.qtype, p.down.data, d_rb, n_ff_host,
                                      d_r0, d_r1, *a_act, t0, nt,
                                      p.y_cpu + static_cast<size_t>(t0) * p.n_embd,
                                      p.n_embd, p.simd_override);
                if (d_scale != 1.0f) {
                    for (int ti = 0; ti < nt; ++ti) {
                        float* dst = p.y_cpu + static_cast<size_t>(t0 + ti) * p.n_embd;
                        for (int r = d_r0; r < d_r1; ++r) dst[r] *= d_scale;
                    }
                }
            }
        } else {
            thread_local std::vector<float> tmp_y;
            const size_t need_y = static_cast<size_t>(kCpuFfnTileT) * static_cast<size_t>(p.n_embd);
            if (tmp_y.size() < need_y) tmp_y.resize(need_y);
            for (int t0 = 0; t0 < p.T; t0 += kCpuFfnTileT) {
                const int nt = std::min(kCpuFfnTileT, p.T - t0);
                cpu_ffn_dot_rows_tile(p.down.qtype, p.down.data, d_rb, n_ff_host,
                                      d_r0, d_r1, *a_act, t0, nt,
                                      tmp_y.data(), p.n_embd, p.simd_override);
                for (int ti = 0; ti < nt; ++ti) {
                    float* dst = p.y_cpu + static_cast<size_t>(t0 + ti) * p.n_embd;
                    const float* src = tmp_y.data() + static_cast<size_t>(ti) * p.n_embd;
                    for (int r = d_r0; r < d_r1; ++r) dst[r] += src[r] * d_scale;
                }
            }
        }
    }
}

// --- Exact FP32 online-softmax attention partial over immutable host-RAM global KV pages ---
bool cpu_attention_prefix_partial(const float* q_head, const CpuKvSliceView& kv,
                                  int kv_head_idx, int start_tok, int end_tok,
                                  float attn_scale,
                                  float& m_cpu, float& l_cpu, float* u_cpu) {
    if (!q_head || !kv.k_data || !kv.v_data || !kv.page_table || !u_cpu) return false;
    if (kv_head_idx < 0 || kv_head_idx >= kv.n_kv_heads) return false;
    if (kv.head_dim <= 0 || kv.page_size <= 0) return false;
    if (kv.kv_qtype != kQTypeF32 && kv.kv_qtype != kQTypeF16 && kv.kv_qtype != kQTypeBF16 &&
        kv.kv_qtype != kQTypeQ8_0 && kv.kv_qtype != kQTypeQ4_1 &&
        kv.kv_qtype != kQTypeQ5_0 && kv.kv_qtype != kQTypeQ4_0) {
        return false;
    }
    const size_t vec_bytes = cpu_ffn_row_bytes(kv.kv_qtype, kv.head_dim);
    if (vec_bytes == 0) return false;

    const int lo = std::max(0, start_tok);
    const int hi = std::min(kv.n_tokens, end_tok);
    m_cpu = -std::numeric_limits<float>::infinity();
    l_cpu = 0.0f;
    for (int d = 0; d < kv.head_dim; ++d) u_cpu[d] = 0.0f;
    if (lo >= hi) return true;

    const size_t k_pb = kv.k_page_bytes ? kv.k_page_bytes
                                        : static_cast<size_t>(kv.page_size) * kv.n_kv_heads * vec_bytes;
    const size_t v_pb = kv.v_page_bytes ? kv.v_page_bytes
                                        : static_cast<size_t>(kv.page_size) * kv.n_kv_heads * vec_bytes;
    const auto* k_base = static_cast<const uint8_t*>(kv.k_data);
    const auto* v_base = static_cast<const uint8_t*>(kv.v_data);

    float k_stack[256];
    float v_stack[256];
    thread_local std::vector<float> k_heap;
    thread_local std::vector<float> v_heap;
    float* k_tmp = k_stack;
    float* v_tmp = v_stack;
    if (kv.head_dim > 256) {
        if (k_heap.size() < static_cast<size_t>(kv.head_dim)) k_heap.resize(static_cast<size_t>(kv.head_dim));
        if (v_heap.size() < static_cast<size_t>(kv.head_dim)) v_heap.resize(static_cast<size_t>(kv.head_dim));
        k_tmp = k_heap.data();
        v_tmp = v_heap.data();
    }

    for (int tok = lo; tok < hi; ++tok) {
        const int log_page = tok / kv.page_size;
        const int page_off = tok % kv.page_size;
        const int32_t phys = kv.page_table[log_page];
        if (phys < 0) return false;

        const size_t slot_off = (static_cast<size_t>(page_off) * kv.n_kv_heads + kv_head_idx) * vec_bytes;
        dequant_kv_vec(kv.kv_qtype, k_base + static_cast<size_t>(phys) * k_pb + slot_off,
                       k_tmp, kv.head_dim);
        dequant_kv_vec(kv.kv_qtype, v_base + static_cast<size_t>(phys) * v_pb + slot_off,
                       v_tmp, kv.head_dim);

        float dot = 0.0f;
        for (int d = 0; d < kv.head_dim; ++d) dot += q_head[d] * k_tmp[d];
        const float score = dot * attn_scale;

        if (score > m_cpu) {
            const float alpha = (l_cpu > 0.0f) ? std::exp(m_cpu - score) : 0.0f;
            m_cpu = score;
            l_cpu = l_cpu * alpha + 1.0f;
            for (int d = 0; d < kv.head_dim; ++d) u_cpu[d] = u_cpu[d] * alpha + v_tmp[d];
        } else {
            const float w = std::exp(score - m_cpu);
            l_cpu += w;
            for (int d = 0; d < kv.head_dim; ++d) u_cpu[d] += w * v_tmp[d];
        }
    }
    return true;
}

} // namespace strata::glimmer
