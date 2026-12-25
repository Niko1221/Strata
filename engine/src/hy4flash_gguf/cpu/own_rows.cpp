// Strata's own CPU row kernels for the Hy4-Flash GGUF engine: the portable scalar tier (the semantic reference of the
// vector tiers), the half conversion, the CPU feature probe and the tier dispatch.  Clean-room, see own_rows.hpp.
//
// This file is compiled with floating-point contraction off (CMake: -ffp-contract=off): the float sequence of the
// header's comment must be executed as written, so that every tier gives the same bits.  Every fused multiply-add the
// contract names is an explicit std::fmaf.
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include "own/act_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(STRATA_OWN_ROWS_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace strata::hy4_flash::cpu::own_rows {
using own::ActBlock;

bool type_supported(int type) {
    return type == kTypeQ8_0 || type == kTypeQ3_K || type == kTypeQ4_K || type == kTypeQ6_K ||
           type == kTypeIQ2_XXS || type == kTypeIQ3_XXS;
}
int block_elems(int type) { return type == kTypeQ8_0 ? 32 : type_supported(type) ? 256 : 0; }
std::size_t block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0: return 34;
        case kTypeQ3_K: return 110;
        case kTypeQ4_K: return 144;
        case kTypeQ6_K: return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ3_XXS: return 98;
        default: return 0;
    }
}
std::size_t row_bytes(int type, std::int64_t k) {
    const int be = block_elems(type);
    return be == 0 ? 0 : static_cast<std::size_t>(k / be) * block_bytes(type);
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    std::uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {  // subnormal half: m * 2^-24, exact in binary32
            const float v = static_cast<float>(m) * 5.9604644775390625e-8f;
            std::uint32_t b;
            std::memcpy(&b, &v, 4);
            bits = b | sign;
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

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
inline int q3k_scale_host(const std::uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

/// The 32 lane partials -> one float: the xor-butterfly 16, 8, 4, 2, 1 of the GPU decode kernels (own/decode_mv.cu), lane 0.
/// (Every lane ends with the same bits: the two operands of each add are the same pair.)
inline float butterfly32(float* v) {
    for (int s = 16; s >= 1; s >>= 1) {
        float t[32];
        for (int i = 0; i < 32; ++i) t[i] = v[i] + v[i ^ s];
        for (int i = 0; i < 32; ++i) v[i] = t[i];
    }
    return v[0];
}

// Rule E (own/act_format.hpp, quantize_act_block) with one guard: a block whose largest magnitude is below 1e-30 is
// flushed to d = 0, s = 0 and all integers 0 (127 / amax would overflow float32 for amax < 3.7e-37 and give NaN
// integers; the flushed values are below 1e-30 in absolute terms).  For every other block the result is bit for bit
// quantize_act_block's.  THE ONE PLACE the scalar tier forms s: s = d * float(sum of the rounded integers).
void quant_scalar(const float* x, std::int64_t k, void* out) {
    ActBlock* o = static_cast<ActBlock*>(out);
    for (std::int64_t b = 0; b < k / 32; ++b) {
        const float* xb = x + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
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
            for (int i = 0; i < 32; ++i) o[b].q[i] = 0;
            o[b].d = 0.0f;
            o[b].s = 0.0f;
        }
    }
}

void unpack_q4k_scales(const std::uint8_t* s, int sc[8], int mn[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = s[j] & 63;
        mn[j] = s[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Q4_K: lane = 8 * (superblock mod 4) + 4 * half + g (g = 64-value group, half = which 16 of the group's 32 bytes).  A lane owns
// 16 values of each of the group's two sub-blocks 2g and 2g+1; the half-0 lane also applies the minimum terms (the half-1
// lane runs the same fmas with a zero minimum, so the bits match the GPU kernel's).  Per superblock, in this order:
//   a = fma(i0, (d*sc_2g)*da_2g, a);  a = fma(-(dmin*mn_2g), sa_2g, a);  a = fma(i1, (d*sc_2g+1)*da_2g+1, a);  a = fma(-(dmin*mn_2g+1), sa_2g+1, a)
void q4k_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                     int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 144;
                const float d = half_to_float(rd16(blk)), dmin = half_to_float(rd16(blk + 2));
                int sc[8], mn[8];
                unpack_q4k_scales(blk + 4, sc, mn);
                const std::uint8_t* qs = blk + 16;
                const int sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    for (int g = 0; g < 4; ++g) {
                        const float dsc0 = d * static_cast<float>(sc[2 * g]), dsc1 = d * static_cast<float>(sc[2 * g + 1]);
                        for (int hf = 0; hf < 2; ++hf) {
                            int i0 = 0, i1 = 0;
                            for (int l = 16 * hf; l < 16 * hf + 16; ++l) {
                                i0 += static_cast<int>(qs[32 * g + l] & 15) * static_cast<int>(a[2 * g].q[l]);
                                i1 += static_cast<int>(qs[32 * g + l] >> 4) * static_cast<int>(a[2 * g + 1].q[l]);
                            }
                            const float mm0 = hf == 0 ? dmin * static_cast<float>(mn[2 * g]) : 0.0f;
                            const float mm1 = hf == 0 ? dmin * static_cast<float>(mn[2 * g + 1]) : 0.0f;
                            float& acc = lane[t][8 * sbl + 4 * hf + g];
                            float v = acc;
                            v = std::fmaf(static_cast<float>(i0), dsc0 * a[2 * g].d, v);
                            v = std::fmaf(-mm0, a[2 * g].s, v);
                            v = std::fmaf(static_cast<float>(i1), dsc1 * a[2 * g + 1].d, v);
                            v = std::fmaf(-mm1, a[2 * g + 1].s, v);
                            acc = v;
                        }
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32(lane[t]);
        }
    }
}

// Q6_K: lane = 16 * (superblock mod 2) + 8 * n + u, n = the 128-half, u in 0..7 owns the 4 consecutive values 4u..4u+3 of each of
// the four 32-runs p = 0..3 of that half.  Per superblock and run p: a = fma(float(sc * isum), d * da, a), isum = the exact dot of
// the lane's 4 quants, sc = the scale of the 16-run the lane's values lie in (byte 192 + 8n + 2p + (u >> 2)).
void q6k_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                     int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 210;
                const std::uint8_t *ql = blk, *qh = blk + 128;
                const float d = half_to_float(rd16(blk + 208));
                std::int8_t q[256];
                for (int n = 0; n < 2; ++n)
                    for (int p = 0; p < 4; ++p)
                        for (int l = 0; l < 32; ++l) {
                            const int byte = ql[64 * n + 32 * (p & 1) + l];
                            const int low4 = p < 2 ? (byte & 15) : (byte >> 4);
                            const int high2 = (qh[32 * n + l] >> (2 * p)) & 3;
                            q[128 * n + 32 * p + l] = static_cast<std::int8_t>(low4 + 16 * high2 - 32);
                        }
                const int h = sb & 1;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    for (int n = 0; n < 2; ++n)
                        for (int u = 0; u < 8; ++u) {
                            float& acc = lane[t][16 * h + 8 * n + u];
                            float v = acc;
                            for (int p = 0; p < 4; ++p) {
                                const ActBlock& ablk = a[4 * n + p];
                                int isum = 0;
                                for (int e = 0; e < 4; ++e)
                                    isum += static_cast<int>(q[128 * n + 32 * p + 4 * u + e]) * static_cast<int>(ablk.q[4 * u + e]);
                                const int sc = static_cast<std::int8_t>(blk[192 + 8 * n + 2 * p + (u >> 2)]);
                                v = std::fmaf(static_cast<float>(sc * isum), d * ablk.d, v);
                            }
                            acc = v;
                        }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32(lane[t]);
        }
    }
}

// Q8_0: lane = 2 * (block mod 16) + part, part = which 16 of the block's 32 quants.  Per block: a = fma(float(isum), dw * da, a).
void q8_0_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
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
                for (int t = 0; t < nn; ++t) {
                    const ActBlock& a = ab(act[t0 + t])[b];
                    for (int part = 0; part < 2; ++part) {
                        int s = 0;
                        for (int l = 16 * part; l < 16 * part + 16; ++l)
                            s += static_cast<int>(static_cast<std::int8_t>(blk[2 + l])) * static_cast<int>(a.q[l]);
                        float& acc = lane[t][2 * (b & 15) + part];
                        acc = std::fmaf(static_cast<float>(s), dw * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32(lane[t]);
        }
    }
}

// Q3_K: lane = 8 * (sb mod 4) + ib (ib = 0..7, 32-value sub-block). Exact int32 dot of each 16-value half,
// combined as isum = s0 * i0 + s1 * i1, then a = fma(float(isum), d * da, a). Matches GPU own/decode_mv.cu bit-for-bit.
void q3k_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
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
                    const int s0 = q3k_scale_host(blk + 96, 8 * n + 2 * qj);
                    const int s1 = q3k_scale_host(blk + 96, 8 * n + 2 * qj + 1);
                    const std::uint8_t* qs = blk + 32 + 32 * n;
                    std::int8_t q[32];
                    for (int l = 0; l < 32; ++l) {
                        const int ql = (qs[l] >> (2 * qj)) & 3;
                        const int hm = (blk[l] >> (4 * n + qj)) & 1;
                        q[l] = static_cast<std::int8_t>(ql - (hm ? 0 : 4));
                    }
                    for (int t = 0; t < nn; ++t) {
                        const ActBlock& a = ab(act[t0 + t])[8 * sb + ib];
                        int i0 = 0, i1 = 0;
                        for (int l = 0; l < 16; ++l) i0 += static_cast<int>(q[l]) * static_cast<int>(a.q[l]);
                        for (int l = 16; l < 32; ++l) i1 += static_cast<int>(q[l]) * static_cast<int>(a.q[l]);
                        const int isum = s0 * i0 + s1 * i1;
                        float& acc = lane[t][8 * sbl + ib];
                        acc = std::fmaf(static_cast<float>(isum), d * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32(lane[t]);
        }
    }
}

// IQ2_XXS: lane = 8 * (sb mod 4) + ib. Exact int32 dot over the 32 signed codebook weights, then
// a = fma(float(isum * sc), (d * 0.125f) * da, a). Matches GPU own/decode_mv.cu bit-for-bit.
void iq2_xxs_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                         int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 66;
                const float deff = half_to_float(rd16(blk)) * 0.125f;
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t* qp = blk + 2 + 8 * ib;
                    const std::uint32_t aux = rd32(qp + 4);
                    const int sc = 2 * static_cast<int>(aux >> 28) + 1;
                    std::int8_t q[32];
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
                        int isum = 0;
                        for (int j = 0; j < 32; ++j) isum += static_cast<int>(q[j]) * static_cast<int>(a.q[j]);
                        float& acc = lane[t][8 * sbl + ib];
                        acc = std::fmaf(static_cast<float>(isum * sc), deff * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32(lane[t]);
        }
    }
}

// IQ3_XXS: lane = 8 * (sb mod 4) + ib. Exact int32 dot over the 32 signed codebook weights, then
// a = fma(float(isum * sc), (d * 0.25f) * da, a). Matches GPU own/decode_mv.cu bit-for-bit.
void iq3_xxs_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                         int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][32] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 98;
                const float deff = half_to_float(rd16(blk)) * 0.25f;
                const std::uint8_t* qs = blk + 2;
                const int sbl = sb & 3;
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint32_t aux = rd32(qs + 64 + 4 * ib);
                    const int sc = 2 * static_cast<int>(aux >> 28) + 1;
                    std::int8_t q[32];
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
                        int isum = 0;
                        for (int j = 0; j < 32; ++j) isum += static_cast<int>(q[j]) * static_cast<int>(a.q[j]);
                        float& acc = lane[t][8 * sbl + ib];
                        acc = std::fmaf(static_cast<float>(isum * sc), deff * a.d, acc);
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly32(lane[t]);
        }
    }
}

const Kernels g_scalar = {Tier::Scalar, "scalar", quant_scalar, q4k_rows_scalar, q6k_rows_scalar,
                          q8_0_rows_scalar, q3k_rows_scalar, iq2_xxs_rows_scalar, iq3_xxs_rows_scalar};

#if defined(STRATA_OWN_ROWS_X86)
struct CpuFeatures {
    bool avx2 = false, f16c = false, avx512 = false, vnni = false;
};

void cpuid_leaf(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int v[4];
    __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(v[i]);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

unsigned long long xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}

CpuFeatures probe() {
    CpuFeatures f;
    unsigned r[4];
    cpuid_leaf(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7) return f;
    cpuid_leaf(1, 0, r);
    const bool osxsave = (r[2] >> 27) & 1u, avx = (r[2] >> 28) & 1u;
    f.f16c = (r[2] >> 29) & 1u;
    const bool fma = (r[2] >> 12) & 1u;   // the vector tiers use fused multiply-add (the contract names fma)
    if (!osxsave || !avx) return f;
    const unsigned long long x = xcr0();
    if ((x & 6u) != 6u) return f;
    unsigned s[4];
    cpuid_leaf(7, 0, s);
    f.avx2 = ((s[1] >> 5) & 1u) && fma;
    const bool zmm_state = (x & 0xE0u) == 0xE0u;
    const bool f512 = (s[1] >> 16) & 1u, dq = (s[1] >> 17) & 1u, bw = (s[1] >> 30) & 1u, vl = (s[1] >> 31) & 1u;
    f.avx512 = zmm_state && f512 && dq && bw && vl;
    f.vnni = f.avx512 && ((s[2] >> 11) & 1u);
    return f;
}

const CpuFeatures& features() {
    static const CpuFeatures f = probe();
    return f;
}
#endif

}  // namespace

const Kernels& scalar_kernels() { return g_scalar; }

bool available(Tier tier) {
    if (tier == Tier::Scalar) return true;
#if defined(STRATA_OWN_ROWS_X86)
    if (tier == Tier::Avx2) return features().avx2 && features().f16c;
    if (tier == Tier::Vnni) return features().avx2 && features().f16c && features().vnni;
#endif
#if defined(STRATA_OWN_ROWS_ARM64)
    if (tier == Tier::Neon) return true;
#endif
    return false;
}

const Kernels& kernels(Tier tier) {
    if (!available(tier)) throw std::runtime_error("hy4-flash CPU rows: this CPU tier is not available");
    switch (tier) {
#if defined(STRATA_OWN_ROWS_X86)
        case Tier::Avx2: return avx2_kernels();
        case Tier::Vnni: return vnni_kernels();
#endif
#if defined(STRATA_OWN_ROWS_ARM64)
        case Tier::Neon: return neon_kernels();
#endif
        default: return g_scalar;
    }
}

const Kernels& best() {
    static const Kernels* chosen = [] {
        if (const char* e = std::getenv("STRATA_HY4_FLASH_CPU_TIER")) {
            const std::string s(e);
            if (s == "scalar") return &g_scalar;
            if (s == "avx2" && available(Tier::Avx2)) return &kernels(Tier::Avx2);
            if (s == "vnni" && available(Tier::Vnni)) return &kernels(Tier::Vnni);
            if (s == "neon" && available(Tier::Neon)) return &kernels(Tier::Neon);
        }
        for (Tier t : {Tier::Vnni, Tier::Avx2, Tier::Neon, Tier::Scalar})
            if (available(t)) return &kernels(t);
        return &g_scalar;
    }();
    return *chosen;
}

}  // namespace strata::hy4_flash::cpu::own_rows
