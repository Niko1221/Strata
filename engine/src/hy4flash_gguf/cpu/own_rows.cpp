// Strata's own CPU row kernels for the Hy4-Flash GGUF engine: the portable scalar tier (the semantic reference of the
// vector tiers), the half conversion, the CPU feature probe and the tier dispatch.  Clean-room, see own_rows.hpp.
//
// This file is compiled with floating-point contraction off (CMake: -ffp-contract=off): the float sequence of the
// header's comment must be executed as written, so that every tier gives the same bits.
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

bool type_supported(int type) { return type == kTypeQ8_0 || type == kTypeQ4_K || type == kTypeQ6_K; }
int block_elems(int type) { return type == kTypeQ8_0 ? 32 : (type == kTypeQ4_K || type == kTypeQ6_K) ? 256 : 0; }
std::size_t block_bytes(int type) { return type == kTypeQ8_0 ? 34 : type == kTypeQ4_K ? 144 : type == kTypeQ6_K ? 210 : 0; }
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

inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline float tree8(const float* l) { return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7])); }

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

void q4k_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                     int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][8] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 144;
                const float d = half_to_float(rd16(blk)), dmin = half_to_float(rd16(blk + 2));
                int sc[8], mn[8];
                unpack_q4k_scales(blk + 4, sc, mn);
                std::int8_t wq[256];
                const std::uint8_t* qs = blk + 16;
                for (int g = 0; g < 4; ++g)
                    for (int l = 0; l < 32; ++l) {
                        wq[64 * g + l] = static_cast<std::int8_t>(qs[32 * g + l] & 15);
                        wq[64 * g + 32 + l] = static_cast<std::int8_t>(qs[32 * g + l] >> 4);
                    }
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    for (int j = 0; j < 8; ++j) {
                        int s = 0;
                        for (int l = 0; l < 32; ++l) s += static_cast<int>(wq[32 * j + l]) * static_cast<int>(a[j].q[l]);
                        const float p1 = (d * static_cast<float>(sc[j])) * a[j].d;
                        const float p2 = p1 * static_cast<float>(s);
                        const float p3 = (dmin * static_cast<float>(mn[j])) * a[j].s;
                        const float term = p2 - p3;
                        lane[t][j] = lane[t][j] + term;
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = tree8(lane[t]);
        }
    }
}

void q6k_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                     int r1, float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][8] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 210;
                const std::uint8_t *ql = blk, *qh = blk + 128;
                const float d = half_to_float(rd16(blk + 208));
                int sc[16];
                for (int s = 0; s < 16; ++s) sc[s] = static_cast<std::int8_t>(blk[192 + s]);
                std::int8_t q[256];
                for (int n = 0; n < 2; ++n)
                    for (int p = 0; p < 4; ++p)
                        for (int l = 0; l < 32; ++l) {
                            const int byte = ql[64 * n + 32 * (p & 1) + l];
                            const int low4 = p < 2 ? (byte & 15) : (byte >> 4);
                            const int high2 = (qh[32 * n + l] >> (2 * p)) & 3;
                            q[128 * n + 32 * p + l] = static_cast<std::int8_t>(low4 + 16 * high2 - 32);
                        }
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    for (int b = 0; b < 8; ++b) {
                        int s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) s0 += static_cast<int>(q[32 * b + l]) * static_cast<int>(a[b].q[l]);
                        for (int l = 16; l < 32; ++l) s1 += static_cast<int>(q[32 * b + l]) * static_cast<int>(a[b].q[l]);
                        const int iv = sc[2 * b] * s0 + sc[2 * b + 1] * s1;
                        const float term = (d * a[b].d) * static_cast<float>(iv);
                        lane[t][b] = lane[t][b] + term;
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = tree8(lane[t]);
        }
    }
}

void q8_0_rows_scalar(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0,
                      int r1, float* const* out) {
    const int nb = static_cast<int>(k / 32);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = std::min(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            float lane[kMaxTokens][8] = {};
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
                const float dw = half_to_float(rd16(blk));
                for (int t = 0; t < nn; ++t) {
                    const ActBlock& a = ab(act[t0 + t])[b];
                    int s = 0;
                    for (int l = 0; l < 32; ++l)
                        s += static_cast<int>(static_cast<std::int8_t>(blk[2 + l])) * static_cast<int>(a.q[l]);
                    const float term = (dw * a.d) * static_cast<float>(s);
                    lane[t][b & 7] = lane[t][b & 7] + term;
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = tree8(lane[t]);
        }
    }
}

const Kernels g_scalar = {Tier::Scalar, "scalar", quant_scalar, q4k_rows_scalar, q6k_rows_scalar, q8_0_rows_scalar};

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
    if (!osxsave || !avx) return f;
    const unsigned long long x = xcr0();
    if ((x & 6u) != 6u) return f;
    unsigned s[4];
    cpuid_leaf(7, 0, s);
    f.avx2 = (s[1] >> 5) & 1u;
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
    return false;
}

const Kernels& kernels(Tier tier) {
    if (!available(tier)) throw std::runtime_error("hy4-flash CPU rows: this CPU tier is not available");
    switch (tier) {
#if defined(STRATA_OWN_ROWS_X86)
        case Tier::Avx2: return avx2_kernels();
        case Tier::Vnni: return vnni_kernels();
#endif
        default: return g_scalar;
    }
}

const Kernels& best() {
    static const Kernels* chosen = [] {
        Tier want = Tier::Vnni;
        if (const char* e = std::getenv("STRATA_HY4_FLASH_CPU_TIER")) {
            const std::string s(e);
            if (s == "scalar") want = Tier::Scalar;
            else if (s == "avx2") want = Tier::Avx2;
        }
        for (Tier t : {Tier::Vnni, Tier::Avx2, Tier::Scalar})
            if (static_cast<int>(t) <= static_cast<int>(want) && available(t)) return &kernels(t);
        return &g_scalar;
    }();
    return *chosen;
}

}  // namespace strata::hy4_flash::cpu::own_rows
