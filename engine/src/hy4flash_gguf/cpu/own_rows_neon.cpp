// ARM64 NEON (+ SDOT) tier of Strata's own CPU row kernels for Hy4.1-Flash (e.g. DGX Spark GB10 aarch64).
// Clean-room, reproduces the exact 32-lane xor-butterfly reduction contract of own_rows.hpp and own/decode_mv.cu
// bit-for-bit. Compiled with -ffp-contract=off so every FMA is explicit std::fmaf.
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "own/act_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

namespace strata::hy4_flash::cpu::own_rows {
using own::ActBlock;
namespace {

namespace iqtab {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline std::uint32_t rd32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline int q3k_scale_arm(const std::uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

inline int dot16_s8(int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b));
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

inline int dot32_s8(const std::int8_t* w, const std::int8_t* a) {
    const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16);
    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, a0);
    acc = vdotq_s32(acc, w1, a1);
    return vaddvq_s32(acc);
#else
    return dot16_s8(w0, a0) + dot16_s8(w1, a1);
#endif
}

inline float butterfly32_neon(float* v) {
    for (int s = 16; s >= 1; s >>= 1) {
        float t[32];
        for (int i = 0; i < 32; ++i) t[i] = v[i] + v[i ^ s];
        for (int i = 0; i < 32; ++i) v[i] = t[i];
    }
    return v[0];
}

void quant_neon(const float* x, std::int64_t k, void* out) {
    ActBlock* o = static_cast<ActBlock*>(out);
    for (std::int64_t b = 0; b < k / 32; ++b) {
        const float* xb = x + 32 * b;
        float32x4_t m = vabsq_f32(vld1q_f32(xb));
        for (int i = 4; i < 32; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        const float amax = vmaxvq_f32(m);
        if (amax >= 1e-30f) {
            const float id = 127.0f / amax;
            int sum_q = 0;
            for (int i = 0; i < 32; ++i) {
                float r = own::round_half_away(xb[i] * id);
                if (r > 127.0f) r = 127.0f;
                if (r < -127.0f) r = -127.0f;
                o[b].q[i] = static_cast<std::int8_t>(r);
                sum_q += static_cast<int>(r);
            }
            o[b].d = amax / 127.0f;
            o[b].s = o[b].d * static_cast<float>(sum_q);
        } else {
            std::memset(o[b].q, 0, 32);
            o[b].d = 0.0f;
            o[b].s = 0.0f;
        }
    }
}

void q4k_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                   int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 144;
                const float d = half_to_float(rd16(blk)), dmin = half_to_float(rd16(blk + 2));
                const std::uint8_t* s = blk + 4;
                int sc[8], mn[8];
                for (int j = 0; j < 4; ++j) { sc[j] = s[j] & 63; mn[j] = s[j + 4] & 63; }
                for (int j = 4; j < 8; ++j) {
                    sc[j] = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
                    mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                }
                const int sbl = sb & 3;
                for (int g = 0; g < 4; ++g) {
                    const uint8x16_t raw0 = vld1q_u8(blk + 16 + 32 * g);
                    const uint8x16_t raw1 = vld1q_u8(blk + 16 + 32 * g + 16);
                    const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, m4));
                    const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, m4));
                    const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                    const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                    const float dsc0 = d * static_cast<float>(sc[2 * g]);
                    const float dsc1 = d * static_cast<float>(sc[2 * g + 1]);
                    const float mm0 = dmin * static_cast<float>(mn[2 * g]);
                    const float mm1 = dmin * static_cast<float>(mn[2 * g + 1]);
                    for (int t = 0; t < nn; ++t) {
                        const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                        const int i0_0 = dot16_s8(lo0, vld1q_s8(a[2 * g].q));
                        const int i1_0 = dot16_s8(hi0, vld1q_s8(a[2 * g + 1].q));
                        const int i0_1 = dot16_s8(lo1, vld1q_s8(a[2 * g].q + 16));
                        const int i1_1 = dot16_s8(hi1, vld1q_s8(a[2 * g + 1].q + 16));
                        float v0 = lane[t][8 * sbl + g];
                        v0 = std::fmaf(static_cast<float>(i0_0), dsc0 * a[2 * g].d, v0);
                        v0 = std::fmaf(-mm0, a[2 * g].s, v0);
                        v0 = std::fmaf(static_cast<float>(i1_0), dsc1 * a[2 * g + 1].d, v0);
                        v0 = std::fmaf(-mm1, a[2 * g + 1].s, v0);
                        lane[t][8 * sbl + g] = v0;
                        float v1 = lane[t][8 * sbl + 4 + g];
                        v1 = std::fmaf(static_cast<float>(i0_1), dsc0 * a[2 * g].d, v1);
                        v1 = std::fmaf(-0.0f, a[2 * g].s, v1);
                        v1 = std::fmaf(static_cast<float>(i1_1), dsc1 * a[2 * g + 1].d, v1);
                        v1 = std::fmaf(-0.0f, a[2 * g + 1].s, v1);
                        lane[t][8 * sbl + 4 + g] = v1;
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_neon(lane[t]);
        }
    }
}

void q6k_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                   int r1, float* const* out) {
    scalar_kernels().q6k(w, rb, k, act, nt, r0, r1, out);
}

void q8_0_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                    int r1, float* const* out) {
    const int nb = static_cast<int>(k / 32);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
                const float dw = half_to_float(rd16(blk));
                const int8x16_t w0 = vld1q_s8(reinterpret_cast<const std::int8_t*>(blk + 2));
                const int8x16_t w1 = vld1q_s8(reinterpret_cast<const std::int8_t*>(blk + 18));
                for (int t = 0; t < nn; ++t) {
                    const ActBlock& a = ab(act[t0 + t])[b];
                    const int s0 = dot16_s8(w0, vld1q_s8(a.q));
                    const int s1 = dot16_s8(w1, vld1q_s8(a.q + 16));
                    const float dd = dw * a.d;
                    lane[t][2 * (b & 15)] = std::fmaf(static_cast<float>(s0), dd, lane[t][2 * (b & 15)]);
                    lane[t][2 * (b & 15) + 1] = std::fmaf(static_cast<float>(s1), dd, lane[t][2 * (b & 15) + 1]);
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_neon(lane[t]);
        }
    }
}

void q3k_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                   int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
                const float d = half_to_float(rd16(blk + 108));
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const int n = ib >> 2, qj = ib & 3;
                    const int s0 = q3k_scale_arm(blk + 96, 8 * n + 2 * qj);
                    const int s1 = q3k_scale_arm(blk + 96, 8 * n + 2 * qj + 1);
                    const std::uint8_t* qs = blk + 32 + 32 * n;
                    alignas(16) std::int8_t q[32];
                    for (int l = 0; l < 32; ++l) {
                        const int ql = (qs[l] >> (2 * qj)) & 3;
                        const int hm = (blk[l] >> (4 * n + qj)) & 1;
                        q[l] = static_cast<std::int8_t>(ql - (hm ? 0 : 4));
                    }
                    const int8x16_t w0 = vld1q_s8(q), w1 = vld1q_s8(q + 16);
                    for (int t = 0; t < nn; ++t) {
                        const ActBlock& a = ab(act[t0 + t])[8 * sb + ib];
                        const int i0 = dot16_s8(w0, vld1q_s8(a.q));
                        const int i1 = dot16_s8(w1, vld1q_s8(a.q + 16));
                        const int isum = s0 * i0 + s1 * i1;
                        float& acc = lane[t][8 * sbl + ib];
                        acc = std::fmaf(static_cast<float>(isum), d * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_neon(lane[t]);
        }
    }
}

void iq2_xxs_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                       int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 66;
                const float d = half_to_float(rd16(blk));
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t* qp = blk + 2 + 8 * ib;
                    const std::uint32_t aux = rd32(qp + 4);
                    // D14: match exact GPU/scalar float rounding order (`db = (d * (0.5f + hi)) * 0.25f`).
                    const float db = (d * (0.5f + static_cast<float>(aux >> 28))) * 0.25f;
                    alignas(16) std::int8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const std::uint64_t g64 = iqtab::iq2xxs_grid[qp[l]];
                        const std::uint8_t sg = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            const int mag = static_cast<int>((g64 >> (8 * j)) & 0xffu);
                            q[8 * l + j] = static_cast<std::int8_t>(((sg >> j) & 1u) ? -mag : mag);
                        }
                    }
                    for (int t = 0; t < nn; ++t) {
                        const ActBlock& a = ab(act[t0 + t])[8 * sb + ib];
                        const int isum = dot32_s8(q, a.q);
                        float& acc = lane[t][8 * sbl + ib];
                        acc = std::fmaf(static_cast<float>(isum), db * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_neon(lane[t]);
        }
    }
}

void iq3_xxs_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                       int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 98;
                const float d = half_to_float(rd16(blk));
                const std::uint8_t* qs = blk + 2;
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint32_t aux = rd32(qs + 64 + 4 * ib);
                    // D14: match exact GPU/scalar float rounding order (`db = (d * (0.5f + hi)) * 0.5f`).
                    const float db = (d * (0.5f + static_cast<float>(aux >> 28))) * 0.5f;
                    alignas(16) std::int8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const std::uint32_t g0 = iqtab::iq3xxs_grid[qs[8 * ib + 2 * l]];
                        const std::uint32_t g1 = iqtab::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                        const std::uint8_t sg = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        for (int j = 0; j < 4; ++j) {
                            const int m0 = static_cast<int>((g0 >> (8 * j)) & 0xffu);
                            const int m1 = static_cast<int>((g1 >> (8 * j)) & 0xffu);
                            q[8 * l + j] = static_cast<std::int8_t>(((sg >> j) & 1u) ? -m0 : m0);
                            q[8 * l + 4 + j] = static_cast<std::int8_t>(((sg >> (j + 4)) & 1u) ? -m1 : m1);
                        }
                    }
                    for (int t = 0; t < nn; ++t) {
                        const ActBlock& a = ab(act[t0 + t])[8 * sb + ib];
                        const int isum = dot32_s8(q, a.q);
                        float& acc = lane[t][8 * sbl + ib];
                        acc = std::fmaf(static_cast<float>(isum), db * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_neon(lane[t]);
        }
    }
}

void q1_0_rows_neon(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                    int r1, float* const* out) {
    const int nb = static_cast<int>(k / 128);
    const uint8x16_t bit_mask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const int8x16_t ones = vdupq_n_s8(1);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
                const float d = half_to_float(rd16(blk));
                const std::uint8_t* qs = blk + 2;
                const int bl = b & 7;
                for (int g = 0; g < 4; ++g) {
                    const uint8x16_t b0 = vcombine_u8(vdup_n_u8(qs[4 * g + 0]), vdup_n_u8(qs[4 * g + 1]));
                    const uint8x16_t b1 = vcombine_u8(vdup_n_u8(qs[4 * g + 2]), vdup_n_u8(qs[4 * g + 3]));
                    const uint8x16_t m0 = vtstq_u8(b0, bit_mask);
                    const uint8x16_t m1 = vtstq_u8(b1, bit_mask);
                    const int8x16_t sgn0 = vbslq_s8(m0, ones, vdupq_n_s8(-1));
                    const int8x16_t sgn1 = vbslq_s8(m1, ones, vdupq_n_s8(-1));
                    for (int t = 0; t < nn; ++t) {
                        const ActBlock& a = ab(act[t0 + t])[4 * b + g];
                        const int isum = dot16_s8(sgn0, vld1q_s8(a.q)) + dot16_s8(sgn1, vld1q_s8(a.q + 16));
                        float& acc = lane[t][4 * bl + g];
                        acc = std::fmaf(static_cast<float>(isum), d * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32_neon(lane[t]);
        }
    }
}

}  // namespace

const Kernels& neon_kernels() {
    const Kernels& sc = scalar_kernels();
    static const Kernels k = {
        Tier::Neon, "neon", quant_neon,
        q4k_rows_neon, q6k_rows_neon, q8_0_rows_neon,
        sc.q2k, q3k_rows_neon, sc.q5k,
        iq2_xxs_rows_neon, sc.iq2_xs, sc.iq2_s,
        iq3_xxs_rows_neon, sc.iq3_s, sc.iq4_xs,
        sc.mxfp4, sc.nvfp4, q1_0_rows_neon,
    };
    return k;
}

}  // namespace strata::hy4_flash::cpu::own_rows

#endif
