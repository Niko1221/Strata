// ncsy_cpu_moe_avx2.cpp - AVX2+FMA+F16C and scalar CPU expert kernels + async overlap thread pool.
// Cleanroom implementation for NemoChonk .strata v3.1 (S2_E8P, S3_K, S4_K, MXFP4, S2_K, S5_K, S6_K, S8_K)
// and GGUF GSQ-RCO (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q8_0) expert codecs.
#include "ncsy_cpu_moe.hpp"
#include "ncsy_iq_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define NCSY_CPU_PAUSE() _mm_pause()
#else
#define NCSY_CPU_PAUSE() std::this_thread::yield()
#endif

namespace ncsy {

namespace {

constexpr int C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9;
constexpr int C_GG_IQ1_S = 31, C_GG_IQ1_M = 32, C_GG_IQ2_XXS = 33, C_GG_IQ2_XS = 34, C_GG_IQ2_S = 35;
constexpr int C_GG_IQ3_XXS = 36, C_GG_IQ3_S = 37, C_GG_IQ4_XS = 38, C_GG_Q4_K = 39, C_GG_Q8_0 = 40;

inline bool is_gguf_code(int code) { return code >= C_GG_IQ1_S && code <= C_GG_Q8_0; }

inline int cpu_sb_bytes(int code) {
    switch (code) {
        case C_S2K: return 70;
        case C_S3K: return 102;
        case C_S4K: return 134;
        case C_S5K: return 166;
        case C_S6K: return 198;
        case C_E8P: return 70;
        case C_S8K: return 262;
        case C_GG_IQ1_S:   return 50;
        case C_GG_IQ1_M:   return 56;
        case C_GG_IQ2_XXS: return 66;
        case C_GG_IQ2_XS:  return 74;
        case C_GG_IQ2_S:   return 82;
        case C_GG_IQ3_XXS: return 98;
        case C_GG_IQ3_S:   return 110;
        case C_GG_IQ4_XS:  return 136;
        case C_GG_Q4_K:    return 144;
        case C_GG_Q8_0:    return 272;
        default: return 0;
    }
}

inline uint16_t rd_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32_le(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float fp16_to_f32_scalar(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            mm &= 0x03FFu;
            out = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float ld_f16_le(const uint8_t* p) {
    return fp16_to_f32_scalar(rd_u16_le(p));
}

inline void fwht128_scalar_1(float* s) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = s[j], b = s[j + len];
                s[j] = a + b;
                s[j + len] = a - b;
            }
        }
    }
    constexpr float inv = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) s[i] *= inv;
}

static const float kE2M1[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

inline float sb_dec_scalar(const CpuMoeTables& T, int code, const uint8_t* sb, int t) {
    const float D = ld_f16_le(sb);
    const float eff = D * T.div255[sb[2 + (t >> 6)]];
    const uint8_t* pl = sb + 6;
    switch (code) {
        case C_S8K: return eff * (float)(int8_t)pl[t];
        case C_S6K: {
            const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case C_S5K: {
            const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 3)] >> (t & 7)) & 1) << 4);
            return eff * ((float)q - 15.5f);
        }
        case C_S4K: {
            const int q = (pl[t >> 1] >> (4 * (t & 1))) & 15;
            return eff * ((float)q - 7.5f);
        }
        case C_S3K: {
            const int q = ((pl[t >> 2] >> (2 * (t & 3))) & 3) | (((pl[64 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case C_S2K: {
            const int q = (pl[t >> 2] >> (2 * (t & 3))) & 3;
            return eff * ((float)q - 1.5f);
        }
        case C_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = pl[2 * b], sg = pl[2 * b + 1];
            const float mag = (float)T.e8p_raw[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

// Exact scalar dot product for one row of any GGUF GSQ-RCO codec (32..40), skipping zero 32-elem subblocks
inline float gguf_row_dot_scalar(int code, const uint8_t* rowp, int K, const float* x, const uint8_t* nz32) {
    const IqHostTables& ht = iq_host_tables();
    const int nsb = K >> 8;
    const size_t sbb = static_cast<size_t>(cpu_sb_bytes(code));
    float acc = 0.f;
    for (int sb_i = 0; sb_i < nsb; ++sb_i) {
        const uint8_t* sb = rowp + static_cast<size_t>(sb_i) * sbb;
        const float* xs = x + sb_i * 256;
        if (code == C_GG_IQ1_S) {
            const float d = ld_f16_le(sb);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint16_t hw = rd_u16_le(sb + 34 + ib * 2);
                const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
                const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
                float sub = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                         (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                    const uint64_t gv = ht.iq1s_grid_s8[idx];
                    const float* xp = xs + ib * 32 + l * 8;
                    for (int j = 0; j < 8; ++j)
                        sub += (static_cast<float>(static_cast<int8_t>((gv >> (8 * j)) & 0xFFu)) + delta) * xp[j];
                }
                acc += sub * dl;
            }
        } else if (code == C_GG_IQ1_M) {
            const uint16_t s0 = rd_u16_le(sb + 48), s1 = rd_u16_le(sb + 50);
            const uint16_t s2 = rd_u16_le(sb + 52), s3 = rd_u16_le(sb + 54);
            const uint16_t db = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = fp16_to_f32_scalar(db);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
                const int sh0 = 6 * (ib & 1);
                const float dl0 = d * static_cast<float>(2 * ((sw >> sh0) & 7u) + 1);
                const float dl1 = d * static_cast<float>(2 * ((sw >> (sh0 + 3)) & 7u) + 1);
                for (int l = 0; l < 4; ++l) {
                    const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
                    const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) |
                                         ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                                  : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
                    const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                    const uint64_t gv = ht.iq1s_grid_s8[idx];
                    const float dl = (l < 2) ? dl0 : dl1;
                    float sub = 0.f;
                    const float* xp = xs + ib * 32 + l * 8;
                    for (int j = 0; j < 8; ++j)
                        sub += (static_cast<float>(static_cast<int8_t>((gv >> (8 * j)) & 0xFFu)) + delta) * xp[j];
                    acc += sub * dl;
                }
            }
        } else if (code == C_GG_IQ2_XXS) {
            const float d = ld_f16_le(sb);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint8_t* gidx = sb + 2 + ib * 8;
                const uint32_t aux = rd_u32_le(gidx + 4);
                const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                float sub = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gv = ht.iq2xxs_grid[gidx[l]];
                    const uint8_t sg = ht.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const float* xp = xs + ib * 32 + l * 8;
                    for (int j = 0; j < 8; ++j) {
                        const float m = static_cast<float>((gv >> (8 * j)) & 0xFFu);
                        sub += ((sg & (1u << j)) ? -m : m) * xp[j];
                    }
                }
                acc += sub * dl;
            }
        } else if (code == C_GG_IQ2_XS) {
            const float d = ld_f16_le(sb);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint8_t scb = sb[66 + ib];
                const float dl0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
                const float dl1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
                float s0 = 0.f, s1 = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t qw = rd_u16_le(sb + 2 + (ib * 4 + l) * 2);
                    const uint64_t gv = ht.iq2xs_grid[qw & 511u];
                    const uint8_t sg = ht.ksigns_iq2xs[qw >> 9];
                    const float* xp = xs + ib * 32 + l * 8;
                    float sub = 0.f;
                    for (int j = 0; j < 8; ++j) {
                        const float m = static_cast<float>((gv >> (8 * j)) & 0xFFu);
                        sub += ((sg & (1u << j)) ? -m : m) * xp[j];
                    }
                    if (l < 2) s0 += sub; else s1 += sub;
                }
                acc += s0 * dl0 + s1 * dl1;
            }
        } else if (code == C_GG_IQ2_S) {
            const float d = ld_f16_le(sb);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint8_t scb = sb[74 + ib];
                const float dl0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
                const float dl1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
                const uint8_t hb = sb[66 + ib];
                float s0 = 0.f, s1 = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                         ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 0x300u);
                    const uint64_t gv = ht.iq2s_grid[idx];
                    const uint8_t sg = sb[34 + ib * 4 + l];
                    const float* xp = xs + ib * 32 + l * 8;
                    float sub = 0.f;
                    for (int j = 0; j < 8; ++j) {
                        const float m = static_cast<float>((gv >> (8 * j)) & 0xFFu);
                        sub += ((sg & (1u << j)) ? -m : m) * xp[j];
                    }
                    if (l < 2) s0 += sub; else s1 += sub;
                }
                acc += s0 * dl0 + s1 * dl1;
            }
        } else if (code == C_GG_IQ3_XXS) {
            const float d = ld_f16_le(sb);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint32_t aux = rd_u32_le(sb + 66 + ib * 4);
                const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                float sub = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = ht.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const uint32_t g0 = ht.iq3xxs_grid[sb[2 + ib * 8 + l * 2 + 0]];
                    const uint32_t g1 = ht.iq3xxs_grid[sb[2 + ib * 8 + l * 2 + 1]];
                    const float* xp = xs + ib * 32 + l * 8;
                    for (int j = 0; j < 4; ++j) {
                        const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                        const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                        sub += ((sg & (1u << j)) ? -m0 : m0) * xp[j];
                        sub += ((sg & (1u << (j + 4))) ? -m1 : m1) * xp[j + 4];
                    }
                }
                acc += sub * dl;
            }
        } else if (code == C_GG_IQ3_S) {
            const float d = ld_f16_le(sb);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint8_t scb = sb[106 + (ib >> 1)];
                const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
                const uint8_t hb = sb[66 + ib];
                float sub = 0.f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                    const uint32_t i1 = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                    const uint32_t g0 = ht.iq3s_grid[i0], g1 = ht.iq3s_grid[i1];
                    const uint8_t sg = sb[74 + ib * 4 + l];
                    const float* xp = xs + ib * 32 + l * 8;
                    for (int j = 0; j < 4; ++j) {
                        const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                        const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                        sub += ((sg & (1u << j)) ? -m0 : m0) * xp[j];
                        sub += ((sg & (1u << (j + 4))) ? -m1 : m1) * xp[j + 4];
                    }
                }
                acc += sub * dl;
            }
        } else if (code == C_GG_IQ4_XS) {
            const float d = ld_f16_le(sb);
            const uint16_t sch = rd_u16_le(sb + 2);
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint8_t scl = sb[4 + (ib >> 1)];
                const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qp = sb + 8 + ib * 16;
                const float* xp = xs + ib * 32;
                float sub = 0.f;
                for (int j = 0; j < 16; ++j) {
                    sub += static_cast<float>(ht.kvalues_iq4nl[qp[j] & 0x0Fu]) * xp[j];
                    sub += static_cast<float>(ht.kvalues_iq4nl[qp[j] >> 4]) * xp[j + 16];
                }
                acc += sub * dl;
            }
        } else if (code == C_GG_Q4_K) {
            const float d = ld_f16_le(sb);
            const float dmin = ld_f16_le(sb + 2);
            const uint8_t* sc12 = sb + 4;
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                uint8_t sc = 0, mn = 0;
                if (ib < 4) { sc = sc12[ib] & 63u; mn = sc12[ib + 4] & 63u; }
                else {
                    sc = static_cast<uint8_t>((sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4));
                    mn = static_cast<uint8_t>((sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4));
                }
                const float dl = d * static_cast<float>(sc);
                const float ml = dmin * static_cast<float>(mn);
                const uint8_t* qp = sb + 16 + ((ib >> 1) << 5);
                const float* xp = xs + ib * 32;
                float sub = 0.f, xsum = 0.f;
                if (ib & 1) {
                    for (int j = 0; j < 32; ++j) { sub += static_cast<float>(qp[j] >> 4) * xp[j]; xsum += xp[j]; }
                } else {
                    for (int j = 0; j < 32; ++j) { sub += static_cast<float>(qp[j] & 0x0Fu) * xp[j]; xsum += xp[j]; }
                }
                acc += sub * dl - ml * xsum;
            }
        } else if (code == C_GG_Q8_0) {
            for (int ib = 0; ib < 8; ++ib) {
                if (nz32 && !nz32[sb_i * 8 + ib]) continue;
                const uint8_t* blk = sb + ib * 34;
                const float d = ld_f16_le(blk);
                const float* xp = xs + ib * 32;
                float sub = 0.f;
                for (int j = 0; j < 32; ++j) sub += static_cast<float>(static_cast<int8_t>(blk[2 + j])) * xp[j];
                acc += sub * d;
            }
        }
    }
    return acc;
}

inline void wait_backoff(unsigned& spins) {
    ++spins;
    if (spins < 256) NCSY_CPU_PAUSE();
    else if (spins < 1024) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(20));
}

}  // namespace

void CpuMoeTables::build(const uint8_t* e8p) {
    if (e8p) std::memcpy(e8p_raw, e8p, 2048);
    else std::memset(e8p_raw, 0, 2048);
    for (int i = 0; i < 256; ++i) {
        div255[i] = static_cast<float>(static_cast<double>(i) / 255.0);
        for (int k = 0; k < 8; ++k) {
            e8p_mag[i][k] = static_cast<float>(e8p_raw[i * 8 + k]);
            sign8[i][k] = ((i >> k) & 1) ? 0x80000000u : 0u;
            s3_hi[i][k] = ((i >> k) & 1) ? 4.0f : 0.0f;
        }
        for (int k = 0; k < 4; ++k) s3_lo[i][k] = static_cast<float>((i >> (2 * k)) & 3) - 3.5f;
        mx_one[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
        mx_half[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 128);
    }
    built = true;
}

bool cpu_supports_avx2() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r1[4], r7[4];
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    const bool osxsave = ((r1[2] >> 27) & 1) != 0;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm = (xcr0 & 6ull) == 6ull;
    const bool avx2 = ((r7[1] >> 5) & 1) != 0;
    const bool fma = ((r1[2] >> 12) & 1) != 0;
    const bool f16c = ((r1[2] >> 29) & 1) != 0;
    return ymm && avx2 && fma && f16c;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

void cpu_rows_dot_scalar(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                         int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8,
                         const uint8_t* nz32) {
    if (is_gguf_code(code)) {
        const size_t rowb = static_cast<size_t>(K >> 8) * static_cast<size_t>(cpu_sb_bytes(code));
        for (int i = 0; i < nrows; ++i) {
            out[i] = gguf_row_dot_scalar(code, base + static_cast<size_t>(r0 + i) * rowb, K, x, nz32);
        }
        return;
    }
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        float acc = 0.f;
        if (code == C_MXFP4) {
            const uint8_t* w = base + (size_t)r * (size_t)(K >> 1);
            const uint8_t* s = base + (size_t)rows * (size_t)(K >> 1) + (size_t)r * (size_t)(K >> 5);
            if (nz8 && nnz8 >= 0) {
                for (int idx = 0; idx < nnz8; ++idx) {
                    const int g8 = nz8[idx];
                    const int k0 = g8 * 8;
                    const float sc = T.mx_one[s[g8 >> 2]];
                    float blk = 0.f;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t bt = w[(k0 >> 1) + j];
                        blk += kE2M1[bt & 15] * x[k0 + 2 * j] + kE2M1[bt >> 4] * x[k0 + 2 * j + 1];
                    }
                    acc += blk * sc;
                }
            } else {
                for (int b = 0; b < (K >> 5); ++b) {
                    float blk = 0.f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t bt = w[b * 16 + j];
                        blk += kE2M1[bt & 15] * x[b * 32 + 2 * j] + kE2M1[bt >> 4] * x[b * 32 + 2 * j + 1];
                    }
                    acc += blk * T.mx_one[s[b]];
                }
            }
        } else {
            const int sbb = cpu_sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int sb_i = 0; sb_i < (K >> 8); ++sb_i) {
                const uint8_t* sb = rowp + (size_t)sb_i * (size_t)sbb;
                for (int t = 0; t < 256; ++t) acc += sb_dec_scalar(T, code, sb, t) * x[sb_i * 256 + t];
            }
        }
        out[i] = acc;
    }
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float fp16_f16c(uint16_t bits) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bits))));
}

inline float sb_scale_avx2(const CpuMoeTables& T, const uint8_t* sb, int j) {
    return fp16_f16c(rd_u16_le(sb)) * T.div255[sb[2 + j]];
}

// Convert 8 unsigned bytes in a uint64_t to 8 floats and apply 8-bit sign mask via XOR
inline __m256 u8x8_signed_f32_avx2(const CpuMoeTables& T, uint64_t u8, uint8_t sgn) {
    const __m128i b8 = _mm_cvtsi64_si128(static_cast<long long>(u8));
    const __m256 f8 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
    const __m256 sm = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(T.sign8[sgn])));
    return _mm256_xor_ps(f8, sm);
}

inline __m256 s8x8_f32_avx2(uint64_t s8) {
    const __m128i b8 = _mm_cvtsi64_si128(static_cast<long long>(s8));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
}

// AVX2+FMA+F16C GGUF IQ* / Q4_K / Q8_0 kernels (R=2 rows in parallel sharing activation loads + nz32 W2 sparsity!)
template <int R>
inline void rows_iq1s_r_avx2(const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        for (int r = 0; r < R; ++r)
            dsup[r] = fp16_f16c(rd_u16_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 50)) * 0.125f;
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            uint16_t hw[R];
            __m256 dv[R], b[R];
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 50;
                hw[r] = rd_u16_le(sb + 34 + ib * 2);
                dv[r] = _mm256_set1_ps((hw[r] & 0x8000u) ? -1.0f : 1.0f);
                b[r] = _mm256_setzero_ps();
            }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 50;
                    const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                         (((static_cast<uint32_t>(hw[r]) >> (3 * l)) & 7u) << 8);
                    const __m256 w = _mm256_add_ps(s8x8_f32_avx2(ht.iq1s_grid_s8x8[idx]), dv[r]);
                    b[r] = _mm256_fmadd_ps(w, xv, b[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const float dl = dsup[r] * static_cast<float>(2 * ((hw[r] >> 12) & 7u) + 1);
                acc[r] = _mm256_fmadd_ps(b[r], _mm256_set1_ps(dl), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq1m_r_avx2(const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        uint16_t scw[R][4];
        float dsup[R];
        for (int r = 0; r < R; ++r) {
            const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 56;
            scw[r][0] = rd_u16_le(sb + 48); scw[r][1] = rd_u16_le(sb + 50);
            scw[r][2] = rd_u16_le(sb + 52); scw[r][3] = rd_u16_le(sb + 54);
            const uint16_t db = static_cast<uint16_t>((scw[r][0] >> 12) | ((scw[r][1] >> 8) & 0x00F0u) |
                                                      ((scw[r][2] >> 4) & 0x0F00u) | (scw[r][3] & 0xF000u));
            dsup[r] = fp16_f16c(db) * 0.125f;
        }
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            __m256 b0[R], b1[R];
            for (int r = 0; r < R; ++r) { b0[r] = _mm256_setzero_ps(); b1[r] = _mm256_setzero_ps(); }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 56;
                    const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
                    const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) |
                                         ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                                  : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
                    const __m256 dv = _mm256_set1_ps((hb & ((l & 1) ? 0x80u : 0x08u)) ? -1.0f : 1.0f);
                    const __m256 w = _mm256_add_ps(s8x8_f32_avx2(ht.iq1s_grid_s8x8[idx]), dv);
                    if (l < 2) b0[r] = _mm256_fmadd_ps(w, xv, b0[r]);
                    else b1[r] = _mm256_fmadd_ps(w, xv, b1[r]);
                }
            }
            const int sh0 = 6 * (ib & 1);
            for (int r = 0; r < R; ++r) {
                const uint16_t sw = scw[r][ib >> 1];
                const float dl0 = dsup[r] * static_cast<float>(2 * ((sw >> sh0) & 7u) + 1);
                const float dl1 = dsup[r] * static_cast<float>(2 * ((sw >> (sh0 + 3)) & 7u) + 1);
                acc[r] = _mm256_fmadd_ps(b0[r], _mm256_set1_ps(dl0), acc[r]);
                acc[r] = _mm256_fmadd_ps(b1[r], _mm256_set1_ps(dl1), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq2xxs_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        for (int r = 0; r < R; ++r)
            dsup[r] = fp16_f16c(rd_u16_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 66)) * 0.25f;
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            uint32_t aux[R];
            const uint8_t* gidx[R];
            __m256 b[R];
            for (int r = 0; r < R; ++r) {
                gidx[r] = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 66 + 2 + ib * 8;
                aux[r] = rd_u32_le(gidx[r] + 4);
                b[r] = _mm256_setzero_ps();
            }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const __m256 w = u8x8_signed_f32_avx2(T, ht.iq2xxs_grid[gidx[r][l]], ht.ksigns_iq2xs[(aux[r] >> (7 * l)) & 127u]);
                    b[r] = _mm256_fmadd_ps(w, xv, b[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const float dl = dsup[r] * (0.5f + static_cast<float>(aux[r] >> 28));
                acc[r] = _mm256_fmadd_ps(b[r], _mm256_set1_ps(dl), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq2xs_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        for (int r = 0; r < R; ++r)
            dsup[r] = fp16_f16c(rd_u16_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 74)) * 0.25f;
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            __m256 b0[R], b1[R];
            for (int r = 0; r < R; ++r) { b0[r] = _mm256_setzero_ps(); b1[r] = _mm256_setzero_ps(); }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 74;
                    const uint16_t qw = rd_u16_le(sb + 2 + (ib * 4 + l) * 2);
                    const __m256 w = u8x8_signed_f32_avx2(T, ht.iq2xs_grid[qw & 511u], ht.ksigns_iq2xs[qw >> 9]);
                    if (l < 2) b0[r] = _mm256_fmadd_ps(w, xv, b0[r]);
                    else b1[r] = _mm256_fmadd_ps(w, xv, b1[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t scb = rowp0[static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 74 + 66 + ib];
                acc[r] = _mm256_fmadd_ps(b0[r], _mm256_set1_ps(dsup[r] * (0.5f + static_cast<float>(scb & 0x0Fu))), acc[r]);
                acc[r] = _mm256_fmadd_ps(b1[r], _mm256_set1_ps(dsup[r] * (0.5f + static_cast<float>(scb >> 4))), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq2s_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        for (int r = 0; r < R; ++r)
            dsup[r] = fp16_f16c(rd_u16_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 82)) * 0.25f;
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            __m256 b0[R], b1[R];
            uint8_t hb[R];
            for (int r = 0; r < R; ++r) {
                b0[r] = _mm256_setzero_ps(); b1[r] = _mm256_setzero_ps();
                hb[r] = rowp0[static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 82 + 66 + ib];
            }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 82;
                    const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                         ((static_cast<uint32_t>(hb[r]) << (8 - 2 * l)) & 0x300u);
                    const __m256 w = u8x8_signed_f32_avx2(T, ht.iq2s_grid[idx], sb[34 + ib * 4 + l]);
                    if (l < 2) b0[r] = _mm256_fmadd_ps(w, xv, b0[r]);
                    else b1[r] = _mm256_fmadd_ps(w, xv, b1[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t scb = rowp0[static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 82 + 74 + ib];
                acc[r] = _mm256_fmadd_ps(b0[r], _mm256_set1_ps(dsup[r] * (0.5f + static_cast<float>(scb & 0x0Fu))), acc[r]);
                acc[r] = _mm256_fmadd_ps(b1[r], _mm256_set1_ps(dsup[r] * (0.5f + static_cast<float>(scb >> 4))), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq3xxs_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        for (int r = 0; r < R; ++r)
            dsup[r] = fp16_f16c(rd_u16_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 98)) * 0.5f;
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            uint32_t aux[R];
            __m256 b[R];
            for (int r = 0; r < R; ++r) {
                aux[r] = rd_u32_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 98 + 66 + ib * 4);
                b[r] = _mm256_setzero_ps();
            }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 98;
                    const uint64_t g8 = static_cast<uint64_t>(ht.iq3xxs_grid[sb[2 + ib * 8 + l * 2 + 0]]) |
                                        (static_cast<uint64_t>(ht.iq3xxs_grid[sb[2 + ib * 8 + l * 2 + 1]]) << 32);
                    const __m256 w = u8x8_signed_f32_avx2(T, g8, ht.ksigns_iq2xs[(aux[r] >> (7 * l)) & 127u]);
                    b[r] = _mm256_fmadd_ps(w, xv, b[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const float dl = dsup[r] * (0.5f + static_cast<float>(aux[r] >> 28));
                acc[r] = _mm256_fmadd_ps(b[r], _mm256_set1_ps(dl), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq3s_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const IqHostTables& ht = iq_host_tables();
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        for (int r = 0; r < R; ++r)
            dsup[r] = fp16_f16c(rd_u16_le(rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 110));
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            uint8_t hb[R];
            __m256 b[R];
            for (int r = 0; r < R; ++r) {
                hb[r] = rowp0[static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 110 + 66 + ib];
                b[r] = _mm256_setzero_ps();
            }
            for (int l = 0; l < 4; ++l) {
                const __m256 xv = _mm256_loadu_ps(xs + ib * 32 + l * 8);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 110;
                    const uint32_t i0 = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + 0]) | ((static_cast<uint32_t>(hb[r]) << (8 - 2 * l)) & 256u);
                    const uint32_t i1 = static_cast<uint32_t>(sb[2 + ib * 8 + l * 2 + 1]) | ((static_cast<uint32_t>(hb[r]) << (7 - 2 * l)) & 256u);
                    const uint64_t g8 = static_cast<uint64_t>(ht.iq3s_grid[i0]) | (static_cast<uint64_t>(ht.iq3s_grid[i1]) << 32);
                    const __m256 w = u8x8_signed_f32_avx2(T, g8, sb[74 + ib * 4 + l]);
                    b[r] = _mm256_fmadd_ps(w, xv, b[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t scb = rowp0[static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 110 + 106 + (ib >> 1)];
                const float dl = dsup[r] * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
                acc[r] = _mm256_fmadd_ps(b[r], _mm256_set1_ps(dl), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_iq4xs_r_avx2(const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq_host_tables().kvalues_iq4nl));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R];
        uint16_t sch[R];
        for (int r = 0; r < R; ++r) {
            const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 136;
            dsup[r] = fp16_f16c(rd_u16_le(sb));
            sch[r] = rd_u16_le(sb + 2);
        }
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            const float* xp = xs + ib * 32;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 136;
                const uint8_t scl = sb[4 + (ib >> 1)];
                const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch[r] >> (2 * ib)) & 3u) << 4));
                const float dl = dsup[r] * static_cast<float>(ls - 32);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 8 + ib * 16));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                __m256 b0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), x0);
                __m256 b1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), x1);
                b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), x2, b0);
                b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), x3, b1);
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b0, b1), _mm256_set1_ps(dl), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_q4k_r_avx2(const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        float dsup[R], dmin[R];
        for (int r = 0; r < R; ++r) {
            const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 144;
            dsup[r] = fp16_f16c(rd_u16_le(sb));
            dmin[r] = fp16_f16c(rd_u16_le(sb + 2));
        }
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            const float* xp = xs + ib * 32;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            const __m256 xsum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 144;
                const uint8_t* sc12 = sb + 4;
                uint8_t sc = 0, mn = 0;
                if (ib < 4) { sc = sc12[ib] & 63u; mn = sc12[ib + 4] & 63u; }
                else {
                    sc = static_cast<uint8_t>((sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4));
                    mn = static_cast<uint8_t>((sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4));
                }
                const uint8_t* qp = sb + 16 + ((ib >> 1) << 5);
                __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
                __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));
                if (ib & 1) { r0 = _mm_and_si128(_mm_srli_epi16(r0, 4), m0f); r1 = _mm_and_si128(_mm_srli_epi16(r1, 4), m0f); }
                else { r0 = _mm_and_si128(r0, m0f); r1 = _mm_and_si128(r1, m0f); }
                __m256 b0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0)), x0);
                __m256 b1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r0, 8))), x1);
                b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1)), x2, b0);
                b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r1, 8))), x3, b1);
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b0, b1), _mm256_set1_ps(dsup[r] * static_cast<float>(sc)), acc[r]);
                acc[r] = _mm256_fnmadd_ps(xsum, _mm256_set1_ps(dmin[r] * static_cast<float>(mn)), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_q80_r_avx2(const uint8_t* rowp0, size_t rowb, int nsb, const float* x, const uint8_t* nz32, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int ib = 0; ib < 8; ++ib) {
            if (nz32 && !nz32[s * 8 + ib]) continue;
            const float* xp = xs + ib * 32;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = rowp0 + static_cast<size_t>(r) * rowb + static_cast<size_t>(s) * 272 + ib * 34;
                const float d = fp16_f16c(rd_u16_le(blk));
                const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
                const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
                __m256 b0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
                __m256 b1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1);
                b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, b0);
                b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, b1);
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b0, b1), _mm256_set1_ps(d), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_e8p_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            uint64_t qw[R][2];
            for (int r = 0; r < R; ++r) std::memcpy(qw[r], rowp0 + (size_t)r * rowb + (size_t)s * 70 + 6 + 16 * j, 16);
            __m256 b[R][2];
            for (int u = 0; u < 8; ++u) {
                const __m256 xv = _mm256_loadu_ps(xs + 64 * j + 8 * u);
                for (int r = 0; r < R; ++r) {
                    const uint32_t pr = (uint32_t)(qw[r][u >> 2] >> (16 * (u & 3)));
                    const __m256 w = _mm256_xor_ps(_mm256_load_ps(T.e8p_mag[pr & 0xFFu]),
                                                   _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)T.sign8[(pr >> 8) & 0xFFu])));
                    if (u < 2) b[r][u] = _mm256_mul_ps(w, xv);
                    else b[r][u & 1] = _mm256_fmadd_ps(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 70;
                acc[r] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale_avx2(T, sb, j)), acc[r]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

template <int R>
inline void rows_s3_r_avx2(const CpuMoeTables& T, const uint8_t* rowp0, size_t rowb, int nsb, const float* x, float* out) {
    __m256 acc[R][2];
    for (int r = 0; r < R; ++r) { acc[r][0] = _mm256_setzero_ps(); acc[r][1] = _mm256_setzero_ps(); }
    for (int s = 0; s < nsb; ++s) {
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[R][2];
            for (int r = 0; r < R; ++r) { b[r][0] = _mm256_setzero_ps(); b[r][1] = _mm256_setzero_ps(); }
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m256 xv = _mm256_loadu_ps(xs + 8 * g);
                for (int r = 0; r < R; ++r) {
                    const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 102;
                    const uint8_t* lo = sb + 6;
                    const uint8_t* hi = sb + 70;
                    const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                    const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                    b[r][u & 1] = _mm256_fmadd_ps(w, xv, b[r][u & 1]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const uint8_t* sb = rowp0 + (size_t)r * rowb + (size_t)s * 102;
                acc[r][j & 1] = _mm256_fmadd_ps(_mm256_add_ps(b[r][0], b[r][1]), _mm256_set1_ps(sb_scale_avx2(T, sb, j)), acc[r][j & 1]);
            }
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(_mm256_add_ps(acc[r][0], acc[r][1]));
}

inline __m256 mx_blk32_avx2(const uint8_t* wp, const float* xs, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8)));
    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1));
    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8)));
    __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(xs));
    __m256 b = _mm256_mul_ps(f1, _mm256_loadu_ps(xs + 8));
    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xs + 16), a);
    b = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xs + 24), b);
    return _mm256_add_ps(a, b);
}

template <int R>
inline void rows_mx_sparse_avx2(const CpuMoeTables& T, const uint8_t* w0, const uint8_t* sc0,
                                size_t rb, size_t sb, const float* x, const int* nz8, int nnz8, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    for (int idx = 0; idx < nnz8; ++idx) {
        const int g8 = nz8[idx];
        const int boff = g8 * 4;
        const int soff = g8 >> 2;
        const __m256 xv = _mm256_loadu_ps(x + g8 * 8);
        for (int r = 0; r < R; ++r) {
            uint32_t raw32;
            std::memcpy(&raw32, w0 + (size_t)r * rb + boff, 4);
            const __m128i raw = _mm_cvtsi32_si128((int)raw32);
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
            const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
            const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0));
            const __m256 sc = _mm256_set1_ps(T.mx_half[sc0[(size_t)r * sb + soff]]);
            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(wf, sc), xv, acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8(acc[r]);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define NCSY_TARGET_SOA16 __attribute__((target("avx512f,avx512dq,avx512bw")))

NCSY_TARGET_SOA16 inline __m512i iq_soa_word(const uint8_t* p, int u) { return _mm512_loadu_si512(p + 32 + u * 64); }

// Each lane owns a different output. The eight accumulators keep the same
// order as the eight AVX2 lanes of each row in the original CPU matrix.
template <int Code>
NCSY_TARGET_SOA16 void cpu_soa16(const uint8_t* weights, int K, int r0, int count, const float* x, float* out,
                                 const uint8_t* nz) {
    const auto& t = iq_host_tables();
    constexpr bool three = Code == C_GG_IQ3_S || Code == C_GG_IQ3_XXS;
    constexpr bool small = Code == C_GG_IQ3_S || Code == C_GG_IQ2_S;
    constexpr int bytes = three ? (small ? 110 : 98) : (small ? 82 : 66);
    const int nsb = K / 256;
    for (int rr = 0; rr < count; rr += 16) {
        __m512 acc[8] = {};
        for (int s = 0; s < nsb; ++s) {
            const auto* p = weights + (size_t(r0 + rr) * nsb + 16 * s) * bytes;
            __m512 d = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
            if constexpr (Code != C_GG_IQ3_S) d = _mm512_mul_ps(d, _mm512_set1_ps(three ? .5f : .25f));
            for (int i = 0; i < 8; ++i) {
                if (nz && !nz[s * 8 + i]) continue;
                __m512i hi, signs, sc;
                // SOA-16 has 16 fp16 scales followed by transposed 32-bit
                // words. IQ3_S and IQ2_S carry explicit high and sign bits.
                if constexpr (small) {
                    hi = _mm512_srli_epi32(iq_soa_word(p, 16 + i / 4), (i % 4) * 8);
                    signs = iq_soa_word(p, (three ? 18 : 8) + i);
                    sc = _mm512_srli_epi32(iq_soa_word(p, three ? 26 : 18 + i / 4), three ? i * 4 : (i % 4) * 8);
                } else {
                    signs = iq_soa_word(p, three ? 16 + i : i * 2 + 1);
                    sc = _mm512_srli_epi32(signs, 28);
                }
                __m512 v[8] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __m512i a, b;
                    if constexpr (three) {
                        const auto bits = iq_soa_word(p, i * 2 + j / 2);
                        auto lo_idx = _mm512_and_si512(_mm512_srli_epi32(bits, (j % 2) * 16), _mm512_set1_epi32(255));
                        auto hi_idx = _mm512_and_si512(_mm512_srli_epi32(bits, (j % 2) * 16 + 8), _mm512_set1_epi32(255));
                        if constexpr (small) {
                            lo_idx = _mm512_or_si512(
                                lo_idx, _mm512_and_si512(_mm512_slli_epi32(hi, 8 - 2 * j), _mm512_set1_epi32(256)));
                            hi_idx = _mm512_or_si512(
                                hi_idx, _mm512_and_si512(_mm512_slli_epi32(hi, 7 - 2 * j), _mm512_set1_epi32(256)));
                        }
                        const uint32_t* grid = small ? t.iq3s_grid : t.iq3xxs_grid;
                        a = _mm512_i32gather_epi32(lo_idx, grid, 4);
                        b = _mm512_i32gather_epi32(hi_idx, grid, 4);
                    } else {
                        auto idx = _mm512_and_si512(_mm512_srli_epi32(iq_soa_word(p, small ? i : i * 2), j * 8),
                                                    _mm512_set1_epi32(255));
                        if constexpr (small)
                            idx = _mm512_or_si512(
                                idx, _mm512_and_si512(_mm512_slli_epi32(hi, 8 - 2 * j), _mm512_set1_epi32(768)));
                        const auto* grid = reinterpret_cast<const uint8_t*>(small ? t.iq2s_grid : t.iq2xxs_grid);
                        a = _mm512_i32gather_epi32(idx, grid, 8);
                        b = _mm512_i32gather_epi32(idx, grid + 4, 8);
                    }
                    auto sg = _mm512_srli_epi32(signs, (small ? 8 : 7) * j);
                    if constexpr (!small) {
                        // The eighth XXS sign is the parity of the lower seven.
                        sg = _mm512_and_si512(sg, _mm512_set1_epi32(127));
                        auto q = _mm512_xor_si512(sg, _mm512_srli_epi32(sg, 4));
                        q = _mm512_xor_si512(q, _mm512_srli_epi32(q, 2));
                        q = _mm512_xor_si512(q, _mm512_srli_epi32(q, 1));
                        sg = _mm512_or_si512(sg, _mm512_slli_epi32(q, 7));
                    }
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        auto bits = l < 4 ? a : b;
                        const auto positive = _mm512_cvtepi32_ps(
                            _mm512_and_si512(_mm512_srli_epi32(bits, (l % 4) * 8), _mm512_set1_epi32(255)));
                        // XOR exactly one sign bit, including signed zero.
                        const auto mask = _mm512_slli_epi32(sg, 31 - l);
                        const auto w = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(positive), mask,
                                                                                     _mm512_set1_epi32(INT32_MIN), 0x78));
                        v[l] = _mm512_fmadd_ps(w, _mm512_set1_ps(x[s * 256 + i * 32 + j * 8 + l]), v[l]);
                    }
                    // IQ2_S scales each group of 16 separately.
                    if (j == 3 || (Code == C_GG_IQ2_S && j == 1)) {
                        const int shift = (Code == C_GG_IQ2_S && j == 3) ? 4 : 0;
                        auto mult =
                            _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(sc, shift), _mm512_set1_epi32(15)));
                        if constexpr (Code == C_GG_IQ3_S)
                            mult = _mm512_fmadd_ps(mult, _mm512_set1_ps(2), _mm512_set1_ps(1));
                        else mult = _mm512_add_ps(mult, _mm512_set1_ps(.5f));
                        auto scale = _mm512_mul_ps(d, mult);
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            acc[l] = _mm512_fmadd_ps(v[l], scale, acc[l]);
                            v[l] = _mm512_setzero_ps();
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int stride = 4; stride; stride /= 2)
            for (int l = 0; l < stride; ++l) acc[l] = _mm512_add_ps(acc[l], acc[l + stride]);
        _mm512_storeu_ps(out + rr, acc[0]);
    }
}
#undef NCSY_TARGET_SOA16

// Share the activation loads across 8 output rows. Each 32-value dot
// keeps the AVX2 lane order and the two independent even/odd accumulators.
__attribute__((target("avx512f,avx512dq")))
void rows_mx_dense_512(const CpuMoeTables& T, const uint8_t* w, const uint8_t* sc,
                       int count, int K, const float* x, float* out) {
    constexpr int Rows = 8;
    const auto lut = _mm512_setr_ps(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const int blocks = K / 32;
    for (int row = 0; row < count; row += Rows) {
        __m256 acc[Rows][2] = {};
        for (int b = 0; b < blocks; b += 2) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const auto* p = w + r * (K / 2) + 16 * b;
                const auto* s = sc + r * blocks + b;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * j));
                    const auto shifted = _mm_srli_epi16(raw, 4);
                    const auto a0 = _mm_unpacklo_epi8(raw, shifted);
                    const auto a1 = _mm_unpackhi_epi8(raw, shifted);
                    // VPERMPS only uses the low four index bits.
                    const auto lo = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(a0), lut);
                    const auto hi = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(a1), lut);
                    const auto* xp = x + 32 * (b + j);
                    const auto v = _mm512_mul_ps(lo, _mm512_loadu_ps(xp));
                    const auto sum = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xp + 16), v);
                    const auto dot = _mm256_add_ps(_mm512_castps512_ps256(sum), _mm512_extractf32x8_ps(sum, 1));
                    acc[r][j] = _mm256_fmadd_ps(dot, _mm256_set1_ps(T.mx_half[s[j]]), acc[r][j]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) out[row + r] = hsum8(_mm256_add_ps(acc[r][0], acc[r][1]));
        w += Rows * (K / 2);
        sc += Rows * blocks;
    }
}
#endif

inline float row_mx_dense_avx2(const CpuMoeTables& T, const uint8_t* w, const uint8_t* sc, int K, const float* x) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm256_fmadd_ps(mx_blk32_avx2(w + 16 * b, x + 32 * b, lut, m0f), _mm256_set1_ps(T.mx_half[sc[b]]), acc0);
        acc1 = _mm256_fmadd_ps(mx_blk32_avx2(w + 16 * (b + 1), x + 32 * (b + 1), lut, m0f), _mm256_set1_ps(T.mx_half[sc[b + 1]]), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

inline __m256 tanh8_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)), _mm256_set1_ps(-7.90531110763549805f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}

inline void post128_avx2_impl(float* h, bool do_relu2, bool do_fwht) {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(h + 8 * i);
    if (do_relu2) {
        const __m256 inv = _mm256_set1_ps(1.0f / 16.0f), c = _mm256_set1_ps(16.0f), z = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) {
            const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, tanh8_avx2(_mm256_mul_ps(v[i], inv))), z);
            v[i] = _mm256_mul_ps(r, r);
        }
    }
    if (do_fwht) {
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (int len = 1; len < 8; len <<= 1) {
            const __m256i idx = _mm256_xor_si256(iota, _mm256_set1_epi32(len));
            const __m256 hi = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(iota, _mm256_set1_epi32(len)), _mm256_set1_epi32(len)));
            for (int i = 0; i < 16; ++i) {
                const __m256 p = _mm256_permutevar8x32_ps(v[i], idx);
                v[i] = _mm256_blendv_ps(_mm256_add_ps(v[i], p), _mm256_sub_ps(p, v[i]), hi);
            }
        }
        for (int d = 1; d < 16; d <<= 1) {
            for (int i = 0; i < 16; ++i) {
                if (!(i & d)) {
                    const __m256 a = v[i], b = v[i + d];
                    v[i] = _mm256_add_ps(a, b);
                    v[i + d] = _mm256_sub_ps(a, b);
                }
            }
        }
        const __m256 s = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 16; ++i) v[i] = _mm256_mul_ps(v[i], s);
    }
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(h + 8 * i, v[i]);
}

}  // namespace

void cpu_rows_dot_avx2(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                       int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8,
                       const uint8_t* nz32) {
    if (is_gguf_code(code) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = static_cast<size_t>(nsb) * static_cast<size_t>(cpu_sb_bytes(code));
        int i = 0;
        switch (code) {
            case C_GG_IQ1_S:
            for (; i + 2 <= nrows; i += 2) rows_iq1s_r_avx2<2>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
            if (i < nrows) rows_iq1s_r_avx2<1>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
            break;
        case C_GG_IQ1_M:
                for (; i + 2 <= nrows; i += 2) rows_iq1m_r_avx2<2>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq1m_r_avx2<1>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_IQ2_XXS:
                for (; i + 2 <= nrows; i += 2) rows_iq2xxs_r_avx2<2>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq2xxs_r_avx2<1>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_IQ2_XS:
                for (; i + 2 <= nrows; i += 2) rows_iq2xs_r_avx2<2>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq2xs_r_avx2<1>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_IQ2_S:
                for (; i + 2 <= nrows; i += 2) rows_iq2s_r_avx2<2>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq2s_r_avx2<1>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_IQ3_XXS:
                for (; i + 2 <= nrows; i += 2) rows_iq3xxs_r_avx2<2>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq3xxs_r_avx2<1>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_IQ3_S:
                for (; i + 2 <= nrows; i += 2) rows_iq3s_r_avx2<2>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq3s_r_avx2<1>(T, base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_IQ4_XS:
                for (; i + 2 <= nrows; i += 2) rows_iq4xs_r_avx2<2>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_iq4xs_r_avx2<1>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_Q4_K:
                for (; i + 2 <= nrows; i += 2) rows_q4k_r_avx2<2>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_q4k_r_avx2<1>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            case C_GG_Q8_0:
                for (; i + 2 <= nrows; i += 2) rows_q80_r_avx2<2>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                if (i < nrows) rows_q80_r_avx2<1>(base + static_cast<size_t>(r0 + i) * rowb, rowb, nsb, x, nz32, out + i);
                return;
            default: break;
        }
    }
    if (code == C_MXFP4 && (K & 63) == 0) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        if (nz8 && nnz8 >= 0 && nnz8 * 3 < (K >> 3) * 2) {
            int i = 0;
            for (; i + 4 <= nrows; i += 4)
                rows_mx_sparse_avx2<4>(T, base + (size_t)(r0 + i) * rb, scb + (size_t)(r0 + i) * sb, rb, sb, x, nz8, nnz8, out + i);
            for (; i < nrows; ++i)
                rows_mx_sparse_avx2<1>(T, base + (size_t)(r0 + i) * rb, scb + (size_t)(r0 + i) * sb, rb, sb, x, nz8, nnz8, out + i);
            return;
        }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
        static const bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
        if (wide && nrows % 8 == 0) {
            return rows_mx_dense_512(T, base + static_cast<size_t>(r0) * rb,
                                     scb + static_cast<size_t>(r0) * sb, nrows, K, x, out);
        }
#endif
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx_dense_avx2(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, x);
        }
        return;
    }
    if (code == C_E8P && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * 70;
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_e8p_r_avx2<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        if (i < nrows) rows_e8p_r_avx2<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        return;
    }
    if (code == C_S3K && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * 102;
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_s3_r_avx2<2>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        if (i < nrows) rows_s3_r_avx2<1>(T, base + (size_t)(r0 + i) * rowb, rowb, nsb, x, out + i);
        return;
    }
    cpu_rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out, nz8, nnz8, nz32);
}

void cpu_fwht128_buf(float* x, int nblocks) {
    for (int b = 0; b < nblocks; ++b) post128_avx2_impl(x + b * 128, false, true);
}

void cpu_post128_relu2_fwht(float* h, bool do_fwht) {
    post128_avx2_impl(h, true, do_fwht);
}

#else

void cpu_rows_dot_avx2(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                       int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8,
                       const uint8_t* nz32) {
    cpu_rows_dot_scalar(T, code, base, rows, K, r0, nrows, x, out, nz8, nnz8, nz32);
}

void cpu_fwht128_buf(float* x, int nblocks) {
    for (int b = 0; b < nblocks; ++b) fwht128_scalar_1(x + b * 128);
}

void cpu_post128_relu2_fwht(float* h, bool do_fwht) {
    for (int i = 0; i < 128; ++i) {
        const float v = h[i];
        const float r = (v > 0.f) ? (16.0f * std::tanh(v * (1.0f / 16.0f))) : 0.f;
        h[i] = r * r;
    }
    if (do_fwht) fwht128_scalar_1(h);
}

#endif

// =============================================================================
// Persistent async thread pool for overlapped GPU/CPU MoE execution
// =============================================================================

CpuSoaDot cpu_soa16_kernel(int code) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && defined(__x86_64__) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool supported = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                                  __builtin_cpu_supports("avx512bw");
    if (!supported) return nullptr;
    switch (code) {
        case C_GG_IQ2_XXS: return cpu_soa16<C_GG_IQ2_XXS>;
        case C_GG_IQ2_S:   return cpu_soa16<C_GG_IQ2_S>;
        case C_GG_IQ3_XXS: return cpu_soa16<C_GG_IQ3_XXS>;
        case C_GG_IQ3_S:   return cpu_soa16<C_GG_IQ3_S>;
    }
#else
    (void)code;
#endif
    return nullptr;
}

CpuMoePool::CpuMoePool(const uint8_t* e8p_table, int threads) {
    T.build(e8p_table);
    use_avx2 = cpu_supports_avx2();
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    if (threads <= 0) {
        if (const char* env = std::getenv("NCSY_CPU_THREADS")) threads = std::atoi(env);
    }
    if (threads <= 0) threads = (int)std::min<unsigned>(16u, std::max<unsigned>(2u, hw / 2));
    nthreads = std::max(1, std::min(32, threads));
    h_buf_.resize((size_t)MAX_JOBS * (size_t)W1_N);
    nz8_buf_.resize((size_t)MAX_JOBS * (size_t)(W1_N / 8));
    nz32_buf_.resize((size_t)MAX_JOBS * (size_t)(W1_N / 32));
    for (int i = 0; i < MAX_JOBS; ++i) {
        p1_left_[i].store(0, std::memory_order_relaxed);
        nnz8_[i].store(-1, std::memory_order_relaxed);
    }
    for (int i = 0; i < nthreads; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
}

CpuMoePool::~CpuMoePool() {
    wait();
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        wake_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    wake_cv_.notify_all();
    for (auto& th : workers_) th.join();
}

void CpuMoePool::run_item(int item) {
    if (item < p1_total_) {
        const int j = item / P1_ITEMS;
        const int b = item % P1_ITEMS;
        const CpuMoeJob& job = jobs_[j];
        float* hm = h_buf_.data() + (size_t)j * W1_N + (size_t)b * P1_BLK;
        const float* x1 = job.rot1 ? job.x_rot : job.x_raw;
        static_assert(P1_BLK % 16 == 0 && P2_BLK % 16 == 0);
        if (job.soa1) job.soa1(job.slab, W1_K, b * P1_BLK, P1_BLK, x1, hm, nullptr);
        else if (use_avx2) cpu_rows_dot_avx2(T, job.w1_code, job.slab, W1_N, W1_K, b * P1_BLK, P1_BLK, x1, hm, nullptr, -1, nullptr);
        else cpu_rows_dot_scalar(T, job.w1_code, job.slab, W1_N, W1_K, b * P1_BLK, P1_BLK, x1, hm, nullptr, -1, nullptr);
        cpu_post128_relu2_fwht(hm, job.rot2 != 0);
        if (p1_left_[j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (job.w2_code == C_MXFP4 && !job.rot2) {
                const float* hj = h_buf_.data() + (size_t)j * W1_N;
                int* dst = nz8_buf_.data() + (size_t)j * (W1_N / 8);
                int cnt = 0;
                for (int g = 0; g < W1_N / 8; ++g) {
                    const float* p = hj + g * 8;
                    if (p[0] != 0.f || p[1] != 0.f || p[2] != 0.f || p[3] != 0.f ||
                        p[4] != 0.f || p[5] != 0.f || p[6] != 0.f || p[7] != 0.f) {
                        dst[cnt++] = g;
                    }
                }
                nnz8_[j].store(cnt, std::memory_order_release);
            } else if (is_gguf_code(job.w2_code) && !job.rot2) {
                const float* hj = h_buf_.data() + (size_t)j * W1_N;
                uint8_t* dst = nz32_buf_.data() + (size_t)j * (W1_N / 32);
                for (int g = 0; g < W1_N / 32; ++g) {
                    const float* p = hj + g * 32;
                    uint8_t any = 0;
                    for (int k = 0; k < 32; ++k) if (p[k] != 0.f) { any = 1; break; }
                    dst[g] = any;
                }
                nnz8_[j].store(1, std::memory_order_release);
            } else {
                nnz8_[j].store(-1, std::memory_order_release);
            }
            p1_done_jobs_.fetch_add(1, std::memory_order_release);
        }
    } else {
        const int p2 = item - p1_total_;
        const int j = p2 / P2_ITEMS;
        const int b = p2 % P2_ITEMS;
        unsigned sp = 0;
        while (p1_left_[j].load(std::memory_order_acquire) > 0) wait_backoff(sp);
        const CpuMoeJob& job = jobs_[j];
        const int* nz = nullptr;
        int nnz = -1;
        const uint8_t* nz32 = nullptr;
        if (job.w2_code == C_MXFP4 && !job.rot2) {
            while ((nnz = nnz8_[j].load(std::memory_order_acquire)) < -1) wait_backoff(sp);
            nz = nz8_buf_.data() + (size_t)j * (W1_N / 8);
        } else if (is_gguf_code(job.w2_code) && !job.rot2) {
            while (nnz8_[j].load(std::memory_order_acquire) < -1) wait_backoff(sp);
            nz32 = nz32_buf_.data() + (size_t)j * (W1_N / 32);
        }
        const float* hj = h_buf_.data() + (size_t)j * W1_N;
        const uint8_t* w2_base = job.w2_ptr ? job.w2_ptr : (job.slab + job.w2_off);
        if (job.soa2) job.soa2(w2_base, W2_K, b * P2_BLK, P2_BLK, hj, job.out + b * P2_BLK, nz32);
        else if (use_avx2) cpu_rows_dot_avx2(T, job.w2_code, w2_base, W2_N, W2_K, b * P2_BLK, P2_BLK, hj, job.out + b * P2_BLK, nz, nnz, nz32);
        else cpu_rows_dot_scalar(T, job.w2_code, w2_base, W2_N, W2_K, b * P2_BLK, P2_BLK, hj, job.out + b * P2_BLK, nz, nnz, nz32);
    }
    done_items_.fetch_add(1, std::memory_order_release);
}

void CpuMoePool::drain_items() {
    for (;;) {
        const int64_t idx = ctr_.fetch_add(1, std::memory_order_acq_rel);
        if (idx < 0 || idx >= total_items_) break;
        run_item((int)idx);
    }
}

void CpuMoePool::worker_loop(int) {
    uint32_t seen = 0;
    for (;;) {
        unsigned sp = 0;
        while (wake_gen_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed)) {
            if (sp < 2000) { NCSY_CPU_PAUSE(); ++sp; }
            else {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [&] { return wake_gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_relaxed); });
                break;
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = wake_gen_.load(std::memory_order_acquire);
        drain_items();
    }
}

void CpuMoePool::submit(const CpuMoeJob* jobs, int n) {
    if (n <= 0) return;
    if (n > MAX_JOBS) n = MAX_JOBS;
    jobs_ = jobs;
    njobs_ = n;
    p1_total_ = n * P1_ITEMS;
    total_items_ = n * (P1_ITEMS + P2_ITEMS);
    done_items_.store(0, std::memory_order_relaxed);
    p1_done_jobs_.store(0, std::memory_order_relaxed);
    for (int j = 0; j < n; ++j) {
        p1_left_[j].store(P1_ITEMS, std::memory_order_relaxed);
        nnz8_[j].store(-2, std::memory_order_relaxed);
    }
    active_batch_.store(true, std::memory_order_release);
    ctr_.store(0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        wake_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    wake_cv_.notify_all();
}

void CpuMoePool::wait() {
    if (!active_batch_.load(std::memory_order_acquire)) return;
    drain_items();
    unsigned sp = 0;
    while (done_items_.load(std::memory_order_acquire) < total_items_) wait_backoff(sp);
    ctr_.store(CLOSED, std::memory_order_release);
    active_batch_.store(false, std::memory_order_release);
}

}  // namespace ncsy
