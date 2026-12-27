// Own dequantisation kernels and the dense fp16 GEMM (see dense_gemm.hpp). Clean-room, from FORMAT-SPEC.md.
#include "dense_gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>

namespace strata::hy4_flash::pgemm {

namespace {

namespace iqtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

constexpr int kF32 = 0, kF16 = 1, kQ4_0 = 2, kQ4_1 = 3, kQ5_0 = 6, kQ5_1 = 7, kQ8_0 = 8, kQ2_K = 10, kQ3_K = 11,
              kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19,
              kIQ4_NL = 20, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23, kIQ1_M = 29, kBF16 = 30, kMXFP4 = 39, kNVFP4 = 40,
              kQ1_0 = 41, kQ2_0 = 42;

constexpr __host__ __device__ int block_elems(int t) {
    return (t == kQ4_0 || t == kQ4_1 || t == kQ5_0 || t == kQ5_1 || t == kQ8_0 || t == kIQ4_NL || t == kMXFP4) ? 32 :
           ((t == kNVFP4 || t == kQ2_0) ? 64 : (t == kQ1_0 ? 128 : 256));
}
constexpr __host__ __device__ int block_bytes(int t) {
    switch (t) {
        case kQ4_0:    return 18;
        case kQ4_1:    return 20;
        case kQ5_0:    return 22;
        case kQ5_1:    return 24;
        case kQ8_0:    return 34;
        case kQ2_K:    return 84;
        case kQ3_K:    return 110;
        case kQ4_K:    return 144;
        case kQ5_K:    return 176;
        case kQ6_K:    return 210;
        case kIQ2_XXS: return 66;
        case kIQ2_XS:  return 74;
        case kIQ3_XXS: return 98;
        case kIQ1_S:   return 50;
        case kIQ4_NL:  return 18;
        case kIQ3_S:   return 110;
        case kIQ2_S:   return 82;
        case kIQ4_XS:  return 136;
        case kIQ1_M:   return 56;
        case kMXFP4:   return 17;
        case kNVFP4:   return 36;
        case kQ1_0:    return 18;
        case kQ2_0:    return 18;
        default:       return 0;
    }
}

__device__ __forceinline__ float dg_ue4m3_half(std::uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu, m = raw & 7;
    if (e == 0) return 0.5f * ldexpf(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.f;
    return 0.5f * ldexpf(1.f + static_cast<float>(m) / 8.f, e - 7);
}

__device__ __forceinline__ float h2f(const std::uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8))));
}

__device__ __forceinline__ std::uint32_t ld32_u(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ unsigned ksigns8_dg(unsigned v) {
    v &= 127u;
    return v | ((static_cast<unsigned>(__popc(v)) & 1u) << 7);
}

__device__ __forceinline__ int q3k_scale_dg(const std::uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

/// The elements of one unit of a row: Q8_0 block (32), Q4_K sub-block (32), Q6_K sub-block (16), as float32.
template <int TYPE>
__device__ __forceinline__ void decode_unit(const std::uint8_t* rowp, long u, float* v) {
    if constexpr (TYPE == kQ8_0) {
        const std::uint8_t* b = rowp + u * 34;
        const float d = h2f(b);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(b[2 + i])));
    } else if constexpr (TYPE == kQ4_K) {
        const std::uint8_t* b = rowp + (u >> 3) * 144;
        const int j = static_cast<int>(u & 7), g = j >> 1, h = j & 1;
        const float d = h2f(b), dmin = h2f(b + 2);
        const std::uint8_t* sc = b + 4;
        int s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6);
            m = (sc[j + 4] >> 4) + 16 * (sc[j] >> 6);
        }
        const float ds = __fmul_rn(d, static_cast<float>(s)), mm = __fmul_rn(dmin, static_cast<float>(m));
        const std::uint8_t* qs = b + 16 + 32 * g;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = h == 0 ? (qs[l] & 15) : (qs[l] >> 4);
            v[l] = __fsub_rn(__fmul_rn(ds, static_cast<float>(q)), mm);
        }
    } else if constexpr (TYPE == kQ3_K) {
        const std::uint8_t* b = rowp + (u >> 3) * 110;
        const int ib = static_cast<int>(u & 7), n = ib >> 2, qj = ib & 3;
        const float d = h2f(b + 108);
        const float ds0 = __fmul_rn(d, static_cast<float>(q3k_scale_dg(b + 96, 8 * n + 2 * qj)));
        const float ds1 = __fmul_rn(d, static_cast<float>(q3k_scale_dg(b + 96, 8 * n + 2 * qj + 1)));
        const std::uint8_t* qs = b + 32 + 32 * n;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int ql = (qs[l] >> (2 * qj)) & 3;
            const int hm = (b[l] >> (4 * n + qj)) & 1;
            const int q = ql - (hm ? 0 : 4);
            v[l] = __fmul_rn(l < 16 ? ds0 : ds1, static_cast<float>(q));
        }
    } else if constexpr (TYPE == kIQ2_XXS) {
        const std::uint8_t* b = rowp + (u >> 3) * 66;
        const int ib = static_cast<int>(u & 7);
        const std::uint8_t* q = b + 2 + 8 * ib;
        const std::uint32_t aux = ld32_u(q + 4);
        const float dl = __fmul_rn(__fmul_rn(h2f(b), 0.125f), static_cast<float>(2 * static_cast<int>(aux >> 28) + 1));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = iqtab::iq2xxs_grid[q[l]];
            const unsigned sg = ksigns8_dg(aux >> (7 * l));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int mag = static_cast<int>((g64 >> (8 * j)) & 0xffu);
                const float sgn = ((sg >> j) & 1u) ? -1.0f : 1.0f;
                v[8 * l + j] = __fmul_rn(dl, sgn * static_cast<float>(mag));
            }
        }
    } else if constexpr (TYPE == kIQ3_XXS) {
        const std::uint8_t* b = rowp + (u >> 3) * 98;
        const int ib = static_cast<int>(u & 7);
        const std::uint8_t* qs = b + 2;
        const std::uint32_t aux = ld32_u(qs + 64 + 4 * ib);
        const float dl = __fmul_rn(__fmul_rn(h2f(b), 0.25f), static_cast<float>(2 * static_cast<int>(aux >> 28) + 1));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t g0 = iqtab::iq3xxs_grid[qs[8 * ib + 2 * l]];
            const std::uint32_t g1 = iqtab::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            const unsigned sg = ksigns8_dg(aux >> (7 * l));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int m0 = static_cast<int>((g0 >> (8 * j)) & 0xffu);
                const int m1 = static_cast<int>((g1 >> (8 * j)) & 0xffu);
                v[8 * l + j] = __fmul_rn(dl, (((sg >> j) & 1u) ? -1.0f : 1.0f) * static_cast<float>(m0));
                v[8 * l + 4 + j] = __fmul_rn(dl, (((sg >> (j + 4)) & 1u) ? -1.0f : 1.0f) * static_cast<float>(m1));
            }
        }
    } else if constexpr (TYPE == kQ6_K) {
        const std::uint8_t* b = rowp + (u >> 4) * 210;
        const int s16 = static_cast<int>(u & 15), n = s16 >> 3, p = (s16 & 7) >> 1, hh = s16 & 1;
        const float d = h2f(b + 208);
        const float ds = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(b[192 + s16])));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int l = 16 * hh + i;
            const int lo = p < 2 ? (b[64 * n + 32 * (p & 1) + l] & 15) : (b[64 * n + 32 * (p & 1) + l] >> 4);
            const int hi = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            v[i] = __fmul_rn(ds, static_cast<float>(lo + 16 * hi - 32));
        }
    } else if constexpr (TYPE == kQ2_K) {
        const std::uint8_t* b = rowp + (u >> 3) * 84;
        const int ib = static_cast<int>(u & 7), n128 = ib >> 2, sub = ib & 3;
        const float d = h2f(b + 80), dmin = h2f(b + 82);
        const float ds0 = __fmul_rn(d, static_cast<float>(b[2 * ib] & 0x0Fu));
        const float mm0 = __fmul_rn(dmin, static_cast<float>(b[2 * ib] >> 4));
        const float ds1 = __fmul_rn(d, static_cast<float>(b[2 * ib + 1] & 0x0Fu));
        const float mm1 = __fmul_rn(dmin, static_cast<float>(b[2 * ib + 1] >> 4));
        const std::uint8_t* q = b + 16 + 32 * n128;
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            v[l]      = __fsub_rn(__fmul_rn(ds0, static_cast<float>((q[l] >> (2 * sub)) & 3)), mm0);
            v[l + 16] = __fsub_rn(__fmul_rn(ds1, static_cast<float>((q[l + 16] >> (2 * sub)) & 3)), mm1);
        }
    } else if constexpr (TYPE == kQ5_K) {
        const std::uint8_t* b = rowp + (u >> 3) * 176;
        const int j = static_cast<int>(u & 7), g = j >> 1, hh = j & 1;
        const std::uint8_t hm = static_cast<std::uint8_t>(1u << j);
        const float d = h2f(b), dmin = h2f(b + 2);
        const std::uint8_t* sc = b + 4;
        int sv, mv;
        if (j < 4) { sv = sc[j] & 63; mv = sc[j + 4] & 63; }
        else { sv = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4); mv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const float ds = __fmul_rn(d, static_cast<float>(sv)), mm = __fmul_rn(dmin, static_cast<float>(mv));
        const std::uint8_t* qh = b + 16;
        const std::uint8_t* ql = b + 48 + 32 * g;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = (hh ? (ql[l] >> 4) : (ql[l] & 15)) + ((qh[l] & hm) ? 16 : 0);
            v[l] = __fsub_rn(__fmul_rn(ds, static_cast<float>(q)), mm);
        }
    } else if constexpr (TYPE == kIQ2_XS) {
        const std::uint8_t* b = rowp + (u >> 3) * 74;
        const int ib = static_cast<int>(u & 7);
        const float d = h2f(b);
        const std::uint8_t sc_byte = b[66 + ib];
        const float db0 = d * (0.5f + static_cast<float>(sc_byte & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc_byte >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint16_t q16 = static_cast<std::uint16_t>(b[2 + 8 * ib + 2 * l] | (unsigned(b[2 + 8 * ib + 2 * l + 1]) << 8));
            const std::uint64_t g64 = iqtab::iq2xs_grid[q16 & 511u];
            const std::uint32_t sn = iqtab::ksigns_iq2xs[q16 >> 9];
            const float db = (l < 2) ? db0 : db1;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = static_cast<float>((g64 >> (8 * k)) & 0xFFu);
                v[8 * l + k] = (sn & (1u << k)) ? -__fmul_rn(db, gv) : __fmul_rn(db, gv);
            }
        }
    } else if constexpr (TYPE == kIQ4_NL) {
        const std::uint8_t* b = rowp + u * 18;
        const float d = h2f(b);
        const std::uint8_t* q = b + 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i]      = __fmul_rn(d, static_cast<float>(iqtab::kvalues_iq4nl[q[i] & 0x0Fu]));
            v[i + 16] = __fmul_rn(d, static_cast<float>(iqtab::kvalues_iq4nl[q[i] >> 4]));
        }
    } else if constexpr (TYPE == kIQ3_S) {
        const std::uint8_t* b = rowp + (u >> 3) * 110;
        const int ib = static_cast<int>(u & 7);
        const float d = h2f(b);
        const int sc_nib = (ib & 1) ? (b[106 + (ib >> 1)] >> 4) : (b[106 + (ib >> 1)] & 0x0Fu);
        const float db = d * (1.0f + 2.0f * static_cast<float>(sc_nib));
        const std::uint32_t qh_b = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx1 = b[2 + 8 * ib + 2 * l] | ((qh_b << (8 - 2 * l)) & 0x100u);
            const int idx2 = b[2 + 8 * ib + 2 * l + 1] | ((qh_b << (7 - 2 * l)) & 0x100u);
            const std::uint32_t g0 = iqtab::iq3s_grid[idx1];
            const std::uint32_t g1 = iqtab::iq3s_grid[idx2];
            const std::uint32_t sn = b[74 + 4 * ib + l];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float gv0 = static_cast<float>((g0 >> (8 * k)) & 0xFFu);
                const float gv1 = static_cast<float>((g1 >> (8 * k)) & 0xFFu);
                v[8 * l + k]     = (sn & (1u << k))       ? -__fmul_rn(db, gv0) : __fmul_rn(db, gv0);
                v[8 * l + 4 + k] = (sn & (1u << (k + 4))) ? -__fmul_rn(db, gv1) : __fmul_rn(db, gv1);
            }
        }
    } else if constexpr (TYPE == kIQ2_S) {
        const std::uint8_t* b = rowp + (u >> 3) * 82;
        const int ib = static_cast<int>(u & 7);
        const float d = h2f(b);
        const std::uint8_t sc_byte = b[74 + ib];
        const float db0 = d * (0.5f + static_cast<float>(sc_byte & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc_byte >> 4)) * 0.25f;
        const std::uint32_t qh_b = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = b[2 + 4 * ib + l] | ((qh_b << (8 - 2 * l)) & 0x300u);
            const std::uint64_t g64 = iqtab::iq2s_grid[idx];
            const std::uint32_t sn = b[34 + 4 * ib + l];
            const float db = (l < 2) ? db0 : db1;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = static_cast<float>((g64 >> (8 * k)) & 0xFFu);
                v[8 * l + k] = (sn & (1u << k)) ? -__fmul_rn(db, gv) : __fmul_rn(db, gv);
            }
        }
    } else if constexpr (TYPE == kIQ4_XS) {
        const std::uint8_t* b = rowp + (u >> 3) * 136;
        const int ib = static_cast<int>(u & 7);
        const float d = h2f(b);
        const std::uint16_t scales_h = static_cast<std::uint16_t>(b[2] | (unsigned(b[3]) << 8));
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const std::uint8_t* q = b + 8 + 16 * ib;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i]      = __fmul_rn(dl, static_cast<float>(iqtab::kvalues_iq4nl[q[i] & 0x0Fu]));
            v[i + 16] = __fmul_rn(dl, static_cast<float>(iqtab::kvalues_iq4nl[q[i] >> 4]));
        }
    } else if constexpr (TYPE == kMXFP4) {
        const std::uint8_t* b = rowp + u * 17;
        const float d = ldexpf(0.5f, static_cast<int>(b[0]) - 127);
        const std::uint8_t* q = b + 1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i]      = __fmul_rn(d, static_cast<float>(iqtab::kvalues_fp4[q[i] & 0x0Fu]));
            v[i + 16] = __fmul_rn(d, static_cast<float>(iqtab::kvalues_fp4[q[i] >> 4]));
        }
    } else if constexpr (TYPE == kNVFP4) {
        // kNVFP4: 64-elem block (36 bytes), unit = 32 elems (u>>1 = block, u&1 = half)
        const std::uint8_t* b = rowp + (u >> 1) * 36;
        const int h = static_cast<int>(u & 1);
        const float d0 = dg_ue4m3_half(b[2 * h]);
        const float d1 = dg_ue4m3_half(b[2 * h + 1]);
        const std::uint8_t* q = b + 4 + 16 * h;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j]      = __fmul_rn(d0, static_cast<float>(iqtab::kvalues_fp4[q[j] & 0x0Fu]));
            v[j + 8]  = __fmul_rn(d0, static_cast<float>(iqtab::kvalues_fp4[q[j] >> 4]));
            v[j + 16] = __fmul_rn(d1, static_cast<float>(iqtab::kvalues_fp4[q[j + 8] & 0x0Fu]));
            v[j + 24] = __fmul_rn(d1, static_cast<float>(iqtab::kvalues_fp4[q[j + 8] >> 4]));
        }
    } else if constexpr (TYPE == kQ1_0) {
        // kQ1_0: 128-elem block (18 bytes), unit = 32 elems (u>>2 = block, u&3 = sub-block)
        const std::uint8_t* b = rowp + (u >> 2) * 18;
        const float d = h2f(b);
        const std::uint8_t* q = b + 2 + (u & 3) * 4;
#pragma unroll
        for (int byte_i = 0; byte_i < 4; ++byte_i) {
            const unsigned bits = q[byte_i];
#pragma unroll
            for (int bit = 0; bit < 8; ++bit) {
                v[byte_i * 8 + bit] = ((bits >> bit) & 1u) ? d : -d;
            }
        }
    } else if constexpr (TYPE == kQ4_0) {
        const std::uint8_t* b = rowp + u * 18;
        const float d = h2f(b);
        const std::uint8_t* q = b + 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i]      = __fmul_rn(d, static_cast<float>(static_cast<int>(q[i] & 0x0Fu) - 8));
            v[i + 16] = __fmul_rn(d, static_cast<float>(static_cast<int>(q[i] >> 4) - 8));
        }
    } else if constexpr (TYPE == kQ4_1) {
        const std::uint8_t* b = rowp + u * 20;
        const float d = h2f(b), m = h2f(b + 2);
        const std::uint8_t* q = b + 4;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i]      = __fmaf_rn(d, static_cast<float>(q[i] & 0x0Fu), m);
            v[i + 16] = __fmaf_rn(d, static_cast<float>(q[i] >> 4), m);
        }
    } else if constexpr (TYPE == kQ5_0) {
        const std::uint8_t* b = rowp + u * 22;
        const float d = h2f(b);
        const std::uint32_t qh = ld32_u(b + 2);
        const std::uint8_t* q = b + 6;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int w0 = (static_cast<int>(q[i] & 0x0Fu) | (static_cast<int>((qh >> i) & 1u) << 4)) - 16;
            const int w1 = (static_cast<int>(q[i] >> 4) | (static_cast<int>((qh >> (i + 16)) & 1u) << 4)) - 16;
            v[i]      = __fmul_rn(d, static_cast<float>(w0));
            v[i + 16] = __fmul_rn(d, static_cast<float>(w1));
        }
    } else if constexpr (TYPE == kQ5_1) {
        const std::uint8_t* b = rowp + u * 24;
        const float d = h2f(b), m = h2f(b + 2);
        const std::uint32_t qh = ld32_u(b + 4);
        const std::uint8_t* q = b + 8;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int w0 = static_cast<int>(q[i] & 0x0Fu) | (static_cast<int>((qh >> i) & 1u) << 4);
            const int w1 = static_cast<int>(q[i] >> 4) | (static_cast<int>((qh >> (i + 16)) & 1u) << 4);
            v[i]      = __fmaf_rn(d, static_cast<float>(w0), m);
            v[i + 16] = __fmaf_rn(d, static_cast<float>(w1), m);
        }
    } else if constexpr (TYPE == kIQ1_S) {
        const std::uint8_t* b = rowp + (u >> 3) * 50;
        const int ib = static_cast<int>(u & 7);
        const float d = h2f(b);
        const unsigned qh = static_cast<unsigned>(b[34 + 2 * ib]) | (static_cast<unsigned>(b[35 + 2 * ib]) << 8);
        const float dl = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((qh >> 12) & 7u) + 1)), 0.125f);
        const int delta8 = (qh & 0x8000u) ? -1 : 1;
        const std::uint8_t* qs = b + 2 + 4 * ib;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned idx = static_cast<unsigned>(qs[l]) | (((qh >> (3 * l)) & 7u) << 8);
            const std::uint32_t g32 = iqtab::iq1s_grid_gpu[idx];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int gv = static_cast<int>((g32 >> (8 * (k & 3) + 4 * (k >> 2))) & 0x0Fu) - 1;
                v[8 * l + k] = __fmul_rn(dl, static_cast<float>(8 * gv + delta8));
            }
        }
    } else if constexpr (TYPE == kIQ1_M) {
        const std::uint8_t* b = rowp + (u >> 3) * 56;
        const int ib = static_cast<int>(u & 7);
        const unsigned sc0 = static_cast<unsigned>(b[48]) | (static_cast<unsigned>(b[49]) << 8);
        const unsigned sc1 = static_cast<unsigned>(b[50]) | (static_cast<unsigned>(b[51]) << 8);
        const unsigned sc2 = static_cast<unsigned>(b[52]) | (static_cast<unsigned>(b[53]) << 8);
        const unsigned sc3 = static_cast<unsigned>(b[54]) | (static_cast<unsigned>(b[55]) << 8);
        const unsigned d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d16)));
        const unsigned scw = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const float dl1 = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((scw >> (6 * (ib & 1) + 0)) & 7u) + 1)), 0.125f);
        const float dl2 = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((scw >> (6 * (ib & 1) + 3)) & 7u) + 1)), 0.125f);
        const unsigned qh0 = b[32 + 2 * ib], qh1 = b[32 + 2 * ib + 1];
        const unsigned idx[4] = {
            static_cast<unsigned>(b[4 * ib + 0]) | ((qh0 << 8) & 0x700u),
            static_cast<unsigned>(b[4 * ib + 1]) | ((qh0 << 4) & 0x700u),
            static_cast<unsigned>(b[4 * ib + 2]) | ((qh1 << 8) & 0x700u),
            static_cast<unsigned>(b[4 * ib + 3]) | ((qh1 << 4) & 0x700u),
        };
        const int d8[4] = {(qh0 & 0x08u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
                           (qh1 & 0x08u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl1 : dl2;
            const std::uint32_t g32 = iqtab::iq1s_grid_gpu[idx[l]];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int gv = static_cast<int>((g32 >> (8 * (k & 3) + 4 * (k >> 2))) & 0x0Fu) - 1;
                v[8 * l + k] = __fmul_rn(dl, static_cast<float>(8 * gv + d8[l]));
            }
        }
    } else {
        // kQ2_0: 64-elem block (18 bytes), unit = 32 elems (u>>1 = block, u&1 = half)
        const std::uint8_t* b = rowp + (u >> 1) * 18;
        const float d = h2f(b);
        const std::uint8_t* q = b + 2 + (u & 1) * 8;
#pragma unroll
        for (int byte_i = 0; byte_i < 8; ++byte_i) {
            const unsigned qb = q[byte_i];
            v[byte_i * 4 + 0] = __fmul_rn(d, static_cast<float>(static_cast<int>((qb >> 0) & 3u) - 1));
            v[byte_i * 4 + 1] = __fmul_rn(d, static_cast<float>(static_cast<int>((qb >> 2) & 3u) - 1));
            v[byte_i * 4 + 2] = __fmul_rn(d, static_cast<float>(static_cast<int>((qb >> 4) & 3u) - 1));
            v[byte_i * 4 + 3] = __fmul_rn(d, static_cast<float>(static_cast<int>((qb >> 6) & 3u) - 1));
        }
    }
}

template <int TYPE>
constexpr __host__ __device__ int unit_elems() { return TYPE == kQ6_K ? 16 : 32; }

template <int TYPE, bool HALF>
__global__ void dq_k(const std::uint8_t* __restrict__ w, long row0, long rows, long cols, void* dst, bool vec) {
    constexpr int N = unit_elems<TYPE>();
    const long upr = cols / N;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * upr) return;
    const long r = i / upr, u = i - r * upr;
    const std::uint8_t* rowp = w + (row0 + r) * (cols / block_elems(TYPE)) * block_bytes(TYPE);
    float v[N];
    decode_unit<TYPE>(rowp, u, v);
    if constexpr (HALF) {
        unsigned short* o = static_cast<unsigned short*>(dst) + r * cols + u * N;
        unsigned int pk[N / 2];
#pragma unroll
        for (int k = 0; k < N / 2; ++k)
            pk[k] = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v[2 * k]))) |
                    (static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v[2 * k + 1]))) << 16);
        if (vec) {
#pragma unroll
            for (int k = 0; k < N / 8; ++k)
                reinterpret_cast<uint4*>(o)[k] = make_uint4(pk[4 * k], pk[4 * k + 1], pk[4 * k + 2], pk[4 * k + 3]);
        } else {
#pragma unroll
            for (int k = 0; k < N / 2; ++k) {
                o[2 * k] = static_cast<unsigned short>(pk[k] & 0xffffu);
                o[2 * k + 1] = static_cast<unsigned short>(pk[k] >> 16);
            }
        }
    } else {
        float* o = static_cast<float*>(dst) + r * cols + u * N;
#pragma unroll
        for (int k = 0; k < N; ++k) o[k] = v[k];
    }
}

template <int TYPE, bool HALF>
__global__ void dq_simple_k(const void* __restrict__ w, long row0, long rows, long cols, void* dst) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const long src = row0 * cols + i;
    float v;
    if constexpr (TYPE == kF32) v = static_cast<const float*>(w)[src];
    else if constexpr (TYPE == kF16) v = __half2float(static_cast<const __half*>(w)[src]);
    else v = __uint_as_float(static_cast<unsigned int>(static_cast<const unsigned short*>(w)[src]) << 16);
    if constexpr (HALF) static_cast<__half*>(dst)[i] = __float2half_rn(v);
    else static_cast<float*>(dst)[i] = v;
}

template <int TYPE, bool HALF>
bool launch_q(const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    constexpr int N = unit_elems<TYPE>();
    if (cols % block_elems(TYPE) != 0) return false;
    const long units = rows * (cols / N);
    const bool vec = HALF && (reinterpret_cast<std::uintptr_t>(dst) & 15) == 0;   // cols % 32 == 0: every unit stays 16-byte aligned
    dq_k<TYPE, HALF><<<static_cast<unsigned>((units + 127) / 128), 128, 0, st>>>(static_cast<const std::uint8_t*>(w), row0, rows, cols, dst, vec);
    return true;
}

template <int TYPE, bool HALF>
bool launch_simple(const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    const long n = rows * cols;
    dq_simple_k<TYPE, HALF><<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(w, row0, rows, cols, dst);
    return true;
}

template <bool HALF>
bool dequant_dispatch(int type, const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    if (rows <= 0 || cols <= 0 || w == nullptr || dst == nullptr) return false;
    switch (type) {
        case kQ4_0:    return launch_q<kQ4_0, HALF>(w, row0, rows, cols, dst, st);
        case kQ4_1:    return launch_q<kQ4_1, HALF>(w, row0, rows, cols, dst, st);
        case kQ5_0:    return launch_q<kQ5_0, HALF>(w, row0, rows, cols, dst, st);
        case kQ5_1:    return launch_q<kQ5_1, HALF>(w, row0, rows, cols, dst, st);
        case kQ8_0:    return launch_q<kQ8_0, HALF>(w, row0, rows, cols, dst, st);
        case kQ2_K:    return launch_q<kQ2_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ3_K:    return launch_q<kQ3_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ4_K:    return launch_q<kQ4_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ5_K:    return launch_q<kQ5_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ6_K:    return launch_q<kQ6_K, HALF>(w, row0, rows, cols, dst, st);
        case kIQ2_XXS: return launch_q<kIQ2_XXS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ2_XS:  return launch_q<kIQ2_XS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ3_XXS: return launch_q<kIQ3_XXS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ1_S:   return launch_q<kIQ1_S, HALF>(w, row0, rows, cols, dst, st);
        case kIQ4_NL:  return launch_q<kIQ4_NL, HALF>(w, row0, rows, cols, dst, st);
        case kIQ3_S:   return launch_q<kIQ3_S, HALF>(w, row0, rows, cols, dst, st);
        case kIQ2_S:   return launch_q<kIQ2_S, HALF>(w, row0, rows, cols, dst, st);
        case kIQ4_XS:  return launch_q<kIQ4_XS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ1_M:   return launch_q<kIQ1_M, HALF>(w, row0, rows, cols, dst, st);
        case kMXFP4:   return launch_q<kMXFP4, HALF>(w, row0, rows, cols, dst, st);
        case kNVFP4:   return launch_q<kNVFP4, HALF>(w, row0, rows, cols, dst, st);
        case kQ1_0:    return launch_q<kQ1_0, HALF>(w, row0, rows, cols, dst, st);
        case kQ2_0:    return launch_q<kQ2_0, HALF>(w, row0, rows, cols, dst, st);
        case kF32:     return launch_simple<kF32, HALF>(w, row0, rows, cols, dst, st);
        case kF16:     return launch_simple<kF16, HALF>(w, row0, rows, cols, dst, st);
        case kBF16:    return launch_simple<kBF16, HALF>(w, row0, rows, cols, dst, st);
        default:       return false;
    }
}

}  // namespace

bool dequant_supported(int type) {
    return block_bytes(type) > 0 || type == kF32 || type == kF16 || type == kBF16;
}

bool dequant_f32(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* dst, void* stream) {
    return dequant_dispatch<false>(type, w, row0, rows, cols, dst, static_cast<cudaStream_t>(stream));
}

bool dequant_f16(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, std::uint16_t* dst, void* stream) {
    return dequant_dispatch<true>(type, w, row0, rows, cols, dst, static_cast<cudaStream_t>(stream));
}

struct DenseGemm::Impl {
    cublasHandle_t h = nullptr;
    cudaStream_t stream = nullptr;
    std::uint16_t* scratch = nullptr;
    std::int64_t scratch_elems = 0;
    ~Impl() {
        if (h != nullptr) cublasDestroy(h);
    }
};

DenseGemm::DenseGemm() : p_(new Impl()) {}
DenseGemm::~DenseGemm() = default;

bool DenseGemm::init_external(void* stream, void* wscratch, std::int64_t wscratch_elems, void* workspace, std::size_t ws_bytes,
                              std::string& err) {
    Impl& s = *p_;
    if (s.h != nullptr) {
        cublasDestroy(s.h);
        s.h = nullptr;
    }
    if (wscratch == nullptr || wscratch_elems <= 0) {
        err = "DenseGemm: no weight scratch";
        return false;
    }
    cublasStatus_t rc = cublasCreate(&s.h);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        err = "DenseGemm: cublasCreate failed, status " + std::to_string(static_cast<int>(rc));
        s.h = nullptr;
        return false;
    }
    s.stream = static_cast<cudaStream_t>(stream);
    cublasSetStream(s.h, s.stream);
    if (workspace != nullptr && ws_bytes > 0) cublasSetWorkspace(s.h, workspace, ws_bytes);
    s.scratch = static_cast<std::uint16_t*>(wscratch);
    s.scratch_elems = wscratch_elems;
    return true;
}

bool DenseGemm::set_stream(void* stream) {
    Impl& s = *p_;
    if (s.h == nullptr) return false;
    s.stream = static_cast<cudaStream_t>(stream);
    return cublasSetStream(s.h, s.stream) == CUBLAS_STATUS_SUCCESS;
}

bool DenseGemm::native(const std::uint16_t* x16, int type, const void* w, float* y, int T, std::int64_t n_out, std::int64_t n_in) {
    Impl& s = *p_;
    if (s.h == nullptr || x16 == nullptr || w == nullptr || y == nullptr || T <= 0 || n_out <= 0 || n_in <= 0) return false;
    if (!dequant_supported(type) || n_in > 2147483647ll || n_out > 2147483647ll) return false;
    const std::int64_t rows_per = s.scratch_elems / n_in;
    if (rows_per <= 0) return false;
    const float one = 1.f, zero = 0.f;
    for (std::int64_t r0 = 0; r0 < n_out; r0 += rows_per) {
        const std::int64_t nr = n_out - r0 < rows_per ? n_out - r0 : rows_per;
        if (!dequant_f16(type, w, r0, nr, n_in, s.scratch, s.stream)) return false;
        const cublasStatus_t rc = cublasGemmEx(s.h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nr), T, static_cast<int>(n_in), &one, s.scratch,
                                               CUDA_R_16F, static_cast<int>(n_in), x16, CUDA_R_16F, static_cast<int>(n_in), &zero, y + r0,
                                               CUDA_R_32F, static_cast<int>(n_out), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

}  // namespace strata::hy4_flash::pgemm
