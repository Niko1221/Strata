// Strata's own decode matvec family for Q4_K / Q6_K / Q8_0 weights against rule E decode activation images.
// Clean-room (FORMAT-SPEC.md, act_format.hpp and public maths only). One templated kernel serves every variant: the
// variants differ only in how an "item" (one weight matrix applied to up to NC activation columns) is addressed.
//
// A warp computes R output rows (and, for a gate/up pair, the same R rows of the second matrix) of every column of its
// item: S = R (or 2R) independent "streams" of weights share each activation load.  Reduction contract (see
// own_decode.hpp): each lane keeps one fp32 partial per (stream, column), fed in a fixed order by the lane's fixed share
// of the row's blocks:
//   Q8_0: warp iteration it covers blocks 16*it .. 16*it+15; lane = 2*(block % 16) + part, part = 16 of the 32 int8.
//   Q4_K: warp iteration it covers superblocks 4*it .. 4*it+3; lane = 8*sbl + 4*hf + g (sbl: superblock, g: 64-element
//         group = sub-blocks 2g, 2g+1, hf: half of the 32-byte quant slice) owns 16 elements of each of the two sub-blocks;
//         the hf == 0 lane also applies the minimum terms.
//   Q6_K: two superblocks a warp iteration (half-warp each); lane = 16*h + 8*n + u reads 4 consecutive quants of the
//         four 32-runs p = 0..3 of 128-half n (16 elements), one exact int32 dot a run, scaled by its sub-block scale.
// then the 32 partials are added by xor-butterfly 16, 8, 4, 2, 1.  R, pairing, window, grouped and multi-column
// launches therefore give each output the same bits.
//
// Decode activation images (own_decode.hpp) must be 16-byte aligned.
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"
#include "own/swiglu_math.hpp"

namespace strata::hy4_flash::own {
namespace {

#ifndef DEC_ABLATE
#define DEC_ABLATE 0   // profiling ablations of the Q8_0 row loop (tools/hy4_flash/decode_ablate.cu): 1 no activation loads, 2 no weight loads
#endif
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = 32 * kWarpsPerBlock;
constexpr int kMaxGridY = 65535;
std::atomic<int> g_rows_override{0};

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ unsigned ld_u8(const char* p) { return __ldg(reinterpret_cast<const unsigned char*>(p)); }
__device__ __forceinline__ unsigned ld_u16(const char* p) { return __ldg(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ unsigned ld_u32(const char* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
/// A 4-byte value at a 2-byte aligned address.
__device__ __forceinline__ unsigned ld_u32_h(const char* p) { return ld_u16(p) | (ld_u16(p + 2) << 16); }
__device__ __forceinline__ float ld_f32(const char* p) { return __ldg(reinterpret_cast<const float*>(p)); }
__device__ __forceinline__ int ld_i32(const char* p) { return __ldg(reinterpret_cast<const int*>(p)); }
__device__ __forceinline__ float2 ld_f32x2(const char* p) { return __ldg(reinterpret_cast<const float2*>(p)); }
__device__ __forceinline__ int4 ld_i32x4(const char* p) { return __ldg(reinterpret_cast<const int4*>(p)); }
__device__ __forceinline__ float4 ld_f32x4(const char* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }
__device__ __forceinline__ float e8m0_half_dev(unsigned e) {
    return __uint_as_float(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
}
__device__ __forceinline__ float dev_ue4m3_half(unsigned raw) {
    const unsigned e = (raw >> 3) & 0x0Fu, m = raw & 7u;
    if (e == 0u) return __fmul_rn(static_cast<float>(m), 9.765625e-4f);
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

template <int T>
struct WType;
template <>
struct WType<kTypeQ8_0> {
    static constexpr int kBlockElems = 32, kBlockBytes = 34;
};
template <>
struct WType<kTypeQ4_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 144;
};
template <>
struct WType<kTypeQ6_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 210;
};
template <>
struct WType<10> {  // Q2_K
    static constexpr int kBlockElems = 256, kBlockBytes = 84;
};
template <>
struct WType<11> {  // Q3_K
    static constexpr int kBlockElems = 256, kBlockBytes = 110;
};
template <>
struct WType<13> {  // Q5_K
    static constexpr int kBlockElems = 256, kBlockBytes = 176;
};
template <>
struct WType<16> {  // IQ2_XXS
    static constexpr int kBlockElems = 256, kBlockBytes = 66;
};
template <>
struct WType<17> {  // IQ2_XS
    static constexpr int kBlockElems = 256, kBlockBytes = 74;
};
template <>
struct WType<18> {  // IQ3_XXS
    static constexpr int kBlockElems = 256, kBlockBytes = 98;
};
template <>
struct WType<20> {  // IQ4_NL
    static constexpr int kBlockElems = 32, kBlockBytes = 18;
};
template <>
struct WType<21> {  // IQ3_S
    static constexpr int kBlockElems = 256, kBlockBytes = 110;
};
template <>
struct WType<22> {  // IQ2_S
    static constexpr int kBlockElems = 256, kBlockBytes = 82;
};
template <>
struct WType<23> {  // IQ4_XS
    static constexpr int kBlockElems = 256, kBlockBytes = 136;
};
template <>
struct WType<39> {  // MXFP4
    static constexpr int kBlockElems = 32, kBlockBytes = 17;
};
template <>
struct WType<40> {  // NVFP4
    static constexpr int kBlockElems = 64, kBlockBytes = 36;
};
template <>
struct WType<41> {  // Q1_0
    static constexpr int kBlockElems = 128, kBlockBytes = 18;
};
template <>
struct WType<2> {   // Q4_0
    static constexpr int kBlockElems = 32, kBlockBytes = 18;
};
template <>
struct WType<3> {   // Q4_1
    static constexpr int kBlockElems = 32, kBlockBytes = 20;
};
template <>
struct WType<6> {   // Q5_0
    static constexpr int kBlockElems = 32, kBlockBytes = 22;
};
template <>
struct WType<7> {   // Q5_1
    static constexpr int kBlockElems = 32, kBlockBytes = 24;
};
template <>
struct WType<19> {  // IQ1_S
    static constexpr int kBlockElems = 256, kBlockBytes = 50;
};
template <>
struct WType<29> {  // IQ1_M
    static constexpr int kBlockElems = 256, kBlockBytes = 56;
};
template <>
struct WType<42> {  // Q2_0
    static constexpr int kBlockElems = 64, kBlockBytes = 18;
};

// ---------------------------------------------------------------------------------------------------------------
// Row functions: add the lane's share of S weight rows' products into acc[s][j] for each of the nc active columns.
// wr[s]: row s; xb: first column's image, cs: byte distance between columns.
// ---------------------------------------------------------------------------------------------------------------

// Activation image accessors (own_decode.hpp): column base xc (16-byte aligned), K values, dsz bytes between d and s.
//   q of block b: xc + 32 b;  d of block b: float at xc + K + 4 b;  s of block b: float at xc + K + dsz + 4 b.

template <int NC, int S>
struct Q8Tile {   // one warp iteration's loads of one lane: S weight streams and NC activation columns
    float dw[S];
    unsigned v[S][4];
    float da[NC];
    int4 a[NC];
};

template <int S>
__device__ __forceinline__ void q8_load_w(float (&dw)[S], unsigned (&v)[S][4], const char* const (&wr)[S], int b, int part) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const char* wp = wr[s] + 34 * b;
        dw[s] = (DEC_ABLATE == 2) ? 0.5f : h2f(ld_u16(wp));
        // the 16 quants start at wp + 2 + 16 part, 2-byte aligned: four aligned words from the word below, the tail as a
        // 16-bit load (never a byte past the block), and a funnel shift when the start is odd-halfword
        const char* a = wp + 2 + 16 * part;
        const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
        const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
        const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
        const unsigned w0 = (DEC_ABLATE == 2) ? (unsigned) b : ld_u32(base), w1 = (DEC_ABLATE == 2) ? (unsigned) (b * 3) : ld_u32(base + 4),
                       w2 = (DEC_ABLATE == 2) ? (unsigned) (b + s) : ld_u32(base + 8), w3 = (DEC_ABLATE == 2) ? (unsigned) (b ^ s) : ld_u32(base + 12);
        const unsigned tl = (DEC_ABLATE == 2) ? 7u : ld_u16(a + 14);
        v[s][0] = __funnelshift_r(w0, w1, sh);
        v[s][1] = __funnelshift_r(w1, w2, sh);
        v[s][2] = __funnelshift_r(w2, w3, sh);
        v[s][3] = __funnelshift_r(w3, tl, sh);
    }
}

template <int NC, int S>
__device__ __forceinline__ void q8_load(Q8Tile<NC, S>& t, const char* const (&wr)[S], const char* xb, size_t cs, int K, int nc,
                                        int b, int part) {
    q8_load_w<S>(t.dw, t.v, wr, b, part);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < nc) {
            const char* xc = xb + j * cs;
            t.da[j] = (DEC_ABLATE == 1) ? 1.0f + 0.01f * (float) (b + j) : ld_f32(xc + K + 4 * b);
            t.a[j] = (DEC_ABLATE == 1) ? make_int4(b + j, b * j, b ^ j, b - j) : ld_i32x4(xc + 32 * (size_t) b + 16 * part);
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q8_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int K, int nc,
                                         int lane, float (&acc)[S][NC]) {
    // lane = 2 * (block % 16) + part: 16 of the 32 quants of one block. For NC <= 2 the loads of the next warp iteration
    // are prefetched before the current one is computed; for NC >= 4 activation columns stream one at a time so register
    // pressure stays well under the 96-reg cap with STACK:0.
    const int part = lane & 1;
    const int bl = lane >> 1;
    if constexpr (NC <= 2) {
        Q8Tile<NC, S> cur, nxt;
        if (bl < nb) q8_load<NC, S>(cur, wr, xb, cs, K, nc, bl, part);
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b0 + 16 + bl < nb) q8_load<NC, S>(nxt, wr, xb, cs, K, nc, b0 + 16 + bl, part);
            if (b < nb) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
#pragma unroll
                        for (int s = 0; s < S; ++s) {
                            int sum = dp4a_s8(static_cast<int>(cur.v[s][0]), cur.a[j].x, 0);
                            sum = dp4a_s8(static_cast<int>(cur.v[s][1]), cur.a[j].y, sum);
                            sum = dp4a_s8(static_cast<int>(cur.v[s][2]), cur.a[j].z, sum);
                            sum = dp4a_s8(static_cast<int>(cur.v[s][3]), cur.a[j].w, sum);
                            acc[s][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(cur.dw[s], cur.da[j]), acc[s][j]);
                        }
                    }
                }
            }
            cur = nxt;
        }
    } else {
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                float dw[S];
                unsigned v[S][4];
                q8_load_w<S>(dw, v, wr, b, part);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const char* xc = xb + j * cs;
                        const float da = (DEC_ABLATE == 1) ? 1.0f + 0.01f * (float) (b + j) : ld_f32(xc + K + 4 * b);
                        const int4 a = (DEC_ABLATE == 1) ? make_int4(b + j, b * j, b ^ j, b - j) : ld_i32x4(xc + 32 * (size_t) b + 16 * part);
#pragma unroll
                        for (int s = 0; s < S; ++s) {
                            int sum = dp4a_s8(static_cast<int>(v[s][0]), a.x, 0);
                            sum = dp4a_s8(static_cast<int>(v[s][1]), a.y, sum);
                            sum = dp4a_s8(static_cast<int>(v[s][2]), a.z, sum);
                            sum = dp4a_s8(static_cast<int>(v[s][3]), a.w, sum);
                            acc[s][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(dw[s], da), acc[s][j]);
                        }
                    }
                }
            }
        }
    }
}

// Q4_K.  A warp iteration covers four superblocks; lane = 8 * sbl + 4 * hf + g: superblock sbl of the iteration, g the
// 64-element group (sub-blocks 2g and 2g+1), hf which 16-byte half of the group's 32-byte quant slice.  A lane owns 16
// elements of each of the two sub-blocks (four dp4a each), so the activation comes in two 16-byte loads a column and the
// scale arithmetic is done once for 32 elements.  The minimum terms of a sub-block are applied by its hf == 0 lane.
template <int NC, int S>
__device__ __forceinline__ void row_q4_k(const char* const (&wr)[S], int nsb, const char* xb, size_t cs, int K, size_t dsz,
                                         int nc, int lane, float (&acc)[S][NC]) {
    const int sbl = lane >> 3;
    const int hf = (lane >> 2) & 1;
    const int g = lane & 3;
    const unsigned sh = (g & 1) * 16;
    const bool hi = g >= 2;
#pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            unsigned dd[S], w0[S], w1[S], w2[S], qs[S][4];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wr[s] + 144 * sb;
                dd[s] = ld_u32(p);
                w0[s] = ld_u32(p + 4);
                w1[s] = ld_u32(p + 8);
                w2[s] = ld_u32(p + 12);
                const char* q = p + 16 + 32 * g + 16 * hf;
#pragma unroll
                for (int i = 0; i < 4; ++i) qs[s][i] = ld_u32(q + 4 * i);
            }
            float dsc0[S], dsc1[S], mm0[S], mm1[S];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const unsigned a0 = w0[s] >> sh, a1 = w1[s] >> sh, a2 = w2[s] >> sh;
                const float d = h2f(dd[s] & 0xffffu), dmin = h2f(dd[s] >> 16);
                // the two 6-bit scales and minimums of sub-blocks 2g, 2g+1, one per byte (FORMAT-SPEC section 3)
                const unsigned scp = hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
                const unsigned mnp = hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
                dsc0[s] = __fmul_rn(d, static_cast<float>(scp & 0xffu));
                dsc1[s] = __fmul_rn(d, static_cast<float>((scp >> 8) & 0xffu));
                mm0[s] = hf == 0 ? __fmul_rn(dmin, static_cast<float>(mnp & 0xffu)) : 0.0f;
                mm1[s] = hf == 0 ? __fmul_rn(dmin, static_cast<float>((mnp >> 8) & 0xffu)) : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + j * cs;
                    const size_t blk = 8 * (size_t) sb + 2 * g;   // the lane's two sub-blocks are blocks blk, blk + 1
                    const float2 ds = ld_f32x2(xc + K + 4 * blk);
                    const float2 ss = ld_f32x2(xc + K + dsz + 4 * blk);
                    const int4 qa = ld_i32x4(xc + 32 * blk + 16 * hf);
                    const int4 qb = ld_i32x4(xc + 32 * blk + 32 + 16 * hf);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int i0 = dp4a_s8(static_cast<int>(qs[s][0] & 0x0f0f0f0fu), qa.x, 0);
                        i0 = dp4a_s8(static_cast<int>(qs[s][1] & 0x0f0f0f0fu), qa.y, i0);
                        i0 = dp4a_s8(static_cast<int>(qs[s][2] & 0x0f0f0f0fu), qa.z, i0);
                        i0 = dp4a_s8(static_cast<int>(qs[s][3] & 0x0f0f0f0fu), qa.w, i0);
                        int i1 = dp4a_s8(static_cast<int>((qs[s][0] >> 4) & 0x0f0f0f0fu), qb.x, 0);
                        i1 = dp4a_s8(static_cast<int>((qs[s][1] >> 4) & 0x0f0f0f0fu), qb.y, i1);
                        i1 = dp4a_s8(static_cast<int>((qs[s][2] >> 4) & 0x0f0f0f0fu), qb.z, i1);
                        i1 = dp4a_s8(static_cast<int>((qs[s][3] >> 4) & 0x0f0f0f0fu), qb.w, i1);
                        float a = acc[s][j];
                        a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0[s], ds.x), a);
                        a = __fmaf_rn(-mm0[s], ss.x, a);
                        a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1[s], ds.y), a);
                        a = __fmaf_rn(-mm1[s], ss.y, a);
                        acc[s][j] = a;
                    }
                }
            }
        }
    }
}

/// (x - 32) in every byte of x, x bytes in 0..63.
__device__ __forceinline__ int bias32_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
}

template <int NC, int S>
__device__ __forceinline__ void row_q6_k(const char* const (&wr)[S], int nsb, const char* xb, size_t cs, int K, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;  // which 16-run of the 32 this lane's four quants lie in
#pragma unroll 2
    for (int it = 0; 2 * it < nsb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nsb) {
            int qv[S][4], sc[S][4];
            float d[S];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wr[s] + 210 * sb;
                const unsigned qla = ld_u32_h(p + 64 * n + 4 * up);
                const unsigned qlb = ld_u32_h(p + 64 * n + 32 + 4 * up);
                const unsigned qh = ld_u32_h(p + 128 + 32 * n + 4 * up);
                d[s] = h2f(ld_u16(p + 208));
                qv[s][0] = bias32_bytes((qla & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
                qv[s][1] = bias32_bytes((qlb & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[s][2] = bias32_bytes(((qla >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[s][3] = bias32_bytes(((qlb >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sc[s][r] = static_cast<int>(static_cast<signed char>(__ldg(reinterpret_cast<const unsigned char*>(p + 192 + 8 * n + 2 * r + sub))));
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + j * cs;
                    const size_t blk = 8 * (size_t) sb + 4 * n;   // the lane's four runs are blocks blk .. blk + 3
                    const float4 da = ld_f32x4(xc + K + 4 * blk);
                    int aq[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) aq[r] = ld_i32(xc + 32 * (blk + r) + 4 * up);
                    const float dav[4] = {da.x, da.y, da.z, da.w};
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        float a = acc[s][j];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int isum = dp4a_s8(qv[s][r], aq[r], 0);
                            a = __fmaf_rn(static_cast<float>(sc[s][r] * isum), __fmul_rn(d[s], dav[r]), a);
                        }
                        acc[s][j] = a;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ int pack_signed_u32(uint32_t g, uint32_t sign_nibble) {
    // Negate byte i in g when bit i of sign_nibble is set (exact two's complement per lane).
    // All IQ grid bytes are strictly non-zero (in [1, 62]), so (g ^ mask) + m01 never carries across bytes.
    const uint32_t m01 = ((sign_nibble & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (m01 * 0xFFu)) + m01);
}

/// Branchless coalesced load of the 66-byte prefix `{ fp16 d; uint8 qs[64]; }` shared by IQ2_XXS, IQ2_XS, IQ3_XXS,
/// and IQ3_S. `blk` is 2-byte aligned; every load stays strictly inside `[blk, blk + 65]` with zero warp divergence.
__device__ __forceinline__ void ld_iq_hdr66(const char* blk, int ib32, unsigned& d_bits, uint32_t& q0, uint32_t& q1) {
    d_bits = ld_u16(blk);
    const char* a = blk + 2 + 8 * ib32;
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
    const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
    const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
    const unsigned w0 = ld_u32(base), w1 = ld_u32(base + 4), tl = ld_u16(a + 6);
    q0 = __funnelshift_r(w0, w1, sh);
    q1 = __funnelshift_r(w1, tl, sh);
}

/// Unpack 4 bytes (`qw`) of nibble pairs through a 16-entry signed int8 LUT via __ldg into two packed int32s.
__device__ __forceinline__ void pack_lut4(uint32_t qw, const int8_t* lut, int& lo_out, int& hi_out) {
    const uint32_t b0 = qw & 0xFFu;
    const uint32_t b1 = (qw >> 8) & 0xFFu;
    const uint32_t b2 = (qw >> 16) & 0xFFu;
    const uint32_t b3 = qw >> 24;
    lo_out = static_cast<int>(
        static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b0 & 0x0Fu)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b1 & 0x0Fu)))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b2 & 0x0Fu)))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b3 & 0x0Fu)))) << 24));
    hi_out = static_cast<int>(
        static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b0 >> 4)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b1 >> 4)))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b2 >> 4)))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(lut + (b3 >> 4)))) << 24));
}

/// Load a 17-byte MXFP4 block at arbitrary 1-byte alignment using aligned __ldg loads strictly within `[blk, blk + 16]`.
__device__ __forceinline__ void ld_mxfp4_blk(const char* blk, unsigned& e, uint32_t (&q)[4]) {
    const unsigned off = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(blk) & 3u);
    if (off == 0u) {
        const uint32_t w0 = ld_u32(blk), w1 = ld_u32(blk + 4), w2 = ld_u32(blk + 8), w3 = ld_u32(blk + 12);
        const uint32_t b16 = ld_u8(blk + 16);
        e = w0 & 0xFFu;
        q[0] = __funnelshift_r(w0, w1, 8);
        q[1] = __funnelshift_r(w1, w2, 8);
        q[2] = __funnelshift_r(w2, w3, 8);
        q[3] = __funnelshift_r(w3, b16, 8);
    } else if (off == 3u) {
        e = ld_u8(blk);
        q[0] = ld_u32(blk + 1);
        q[1] = ld_u32(blk + 5);
        q[2] = ld_u32(blk + 9);
        q[3] = ld_u32(blk + 13);
    } else if (off == 2u) {
        const uint32_t h0 = ld_u16(blk);
        const uint32_t w0 = ld_u32(blk + 2), w1 = ld_u32(blk + 6), w2 = ld_u32(blk + 10);
        const uint32_t tail = ld_u16(blk + 14) | (ld_u8(blk + 16) << 16);
        e = h0 & 0xFFu;
        q[0] = (h0 >> 8) | (w0 << 8);
        q[1] = __funnelshift_r(w0, w1, 24);
        q[2] = __funnelshift_r(w1, w2, 24);
        q[3] = __funnelshift_r(w2, tail, 24);
    } else {
        e = ld_u8(blk);
        const uint32_t h1 = ld_u16(blk + 1);
        const uint32_t w0 = ld_u32(blk + 3), w1 = ld_u32(blk + 7), w2 = ld_u32(blk + 11);
        const uint32_t h2 = ld_u16(blk + 15);
        q[0] = h1 | (w0 << 16);
        q[1] = __funnelshift_r(w0, w1, 16);
        q[2] = __funnelshift_r(w1, w2, 16);
        q[3] = __funnelshift_r(w2, h2, 16);
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq2_s(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                          int lane, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        float db0[S], db1[S];
        uint32_t q4[S], s4[S], qh[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 82;
            const float d = h2f(ld_u16(blk));
            q4[s] = ld_u32_h(blk + 2 + 4 * ib32);
            s4[s] = ld_u32_h(blk + 34 + 4 * ib32);
            qh[s] = ld_u8(blk + 66 + ib32);
            const unsigned sc_b = ld_u8(blk + 74 + ib32);
            db0[s] = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b & 0x0Fu))), 0.25f);
            db1[s] = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b >> 4))), 0.25f);
        }
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv = q4[s], sv = s4[s], qhb = qh[s];
                const uint64_t g0 = __ldg(iq2s_grid + ((qv & 0xFFu) | ((qhb << 8) & 0x300u)));
                const uint64_t g1 = __ldg(iq2s_grid + (((qv >> 8) & 0xFFu) | ((qhb << 6) & 0x300u)));
                const uint64_t g2 = __ldg(iq2s_grid + (((qv >> 16) & 0xFFu) | ((qhb << 4) & 0x300u)));
                const uint64_t g3 = __ldg(iq2s_grid + ((qv >> 24) | ((qhb << 2) & 0x300u)));
                int isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g0), sv & 0x0Fu), xa0.x, 0);
                isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g0 >> 32), (sv >> 4) & 0x0Fu), xa0.y, isum0);
                isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g1), (sv >> 8) & 0x0Fu), xa0.z, isum0);
                isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g1 >> 32), (sv >> 12) & 0x0Fu), xa0.w, isum0);
                int isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g2), (sv >> 16) & 0x0Fu), xa1.x, 0);
                isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g2 >> 32), (sv >> 20) & 0x0Fu), xa1.y, isum1);
                isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g3), (sv >> 24) & 0x0Fu), xa1.z, isum1);
                isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g3 >> 32), sv >> 28), xa1.w, isum1);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum0), __fmul_rn(db0[s], da), acc[s][0]);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum1), __fmul_rn(db1[s], da), acc[s][0]);
            }
        } else {
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv = q4[s], sv = s4[s], qhb = qh[s];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = ((qv >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
                    const uint64_t g64 = __ldg(iq2s_grid + idx);
                    const uint32_t sn = (sv >> (8 * l)) & 0xFFu;
                    wp[s][2 * l]     = pack_signed_u32(static_cast<uint32_t>(g64), sn & 0x0Fu);
                    wp[s][2 * l + 1] = pack_signed_u32(static_cast<uint32_t>(g64 >> 32), sn >> 4);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum0 = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum0 = dp4a_s8(wp[s][1], xa0.y, isum0);
                        isum0 = dp4a_s8(wp[s][2], xa0.z, isum0);
                        isum0 = dp4a_s8(wp[s][3], xa0.w, isum0);
                        int isum1 = dp4a_s8(wp[s][4], xa1.x, 0);
                        isum1 = dp4a_s8(wp[s][5], xa1.y, isum1);
                        isum1 = dp4a_s8(wp[s][6], xa1.z, isum1);
                        isum1 = dp4a_s8(wp[s][7], xa1.w, isum1);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum0), __fmul_rn(db0[s], da), acc[s][c]);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum1), __fmul_rn(db1[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq3_s(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                          int lane, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        float db[S];
        uint32_t q0[S], q1[S], s4[S], qh[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 110;
            unsigned d_bits;
            ld_iq_hdr66(blk, ib32, d_bits, q0[s], q1[s]);
            qh[s] = ld_u8(blk + 66 + ib32);
            s4[s] = ld_u32_h(blk + 74 + 4 * ib32);
            const uint32_t sc4 = ld_u32_h(blk + 106);
            const unsigned sc_nib = (sc4 >> (4 * ib32)) & 0x0Fu;
            db[s] = __fmul_rn(h2f(d_bits), __fadd_rn(1.0f, __fmul_rn(2.0f, static_cast<float>(sc_nib))));
        }
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv0 = q0[s], qv1 = q1[s], sv = s4[s], qhb = qh[s];
                int isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + ((qv0 & 0xFFu) | ((qhb << 8) & 0x100u))), sv & 0x0Fu), xa0.x, 0);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + (((qv0 >> 8) & 0xFFu) | ((qhb << 7) & 0x100u))), (sv >> 4) & 0x0Fu), xa0.y, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + (((qv0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u))), (sv >> 8) & 0x0Fu), xa0.z, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + ((qv0 >> 24) | ((qhb << 5) & 0x100u))), (sv >> 12) & 0x0Fu), xa0.w, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + ((qv1 & 0xFFu) | ((qhb << 4) & 0x100u))), (sv >> 16) & 0x0Fu), xa1.x, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + (((qv1 >> 8) & 0xFFu) | ((qhb << 3) & 0x100u))), (sv >> 20) & 0x0Fu), xa1.y, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + (((qv1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u))), (sv >> 24) & 0x0Fu), xa1.z, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3s_grid + ((qv1 >> 24) | ((qhb << 1) & 0x100u))), sv >> 28), xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db[s], da), acc[s][0]);
            }
        } else {
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv0 = q0[s], qv1 = q1[s], sv = s4[s], qhb = qh[s];
                wp[s][0] = pack_signed_u32(__ldg(iq3s_grid + ((qv0 & 0xFFu) | ((qhb << 8) & 0x100u))), sv & 0x0Fu);
                wp[s][1] = pack_signed_u32(__ldg(iq3s_grid + (((qv0 >> 8) & 0xFFu) | ((qhb << 7) & 0x100u))), (sv >> 4) & 0x0Fu);
                wp[s][2] = pack_signed_u32(__ldg(iq3s_grid + (((qv0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u))), (sv >> 8) & 0x0Fu);
                wp[s][3] = pack_signed_u32(__ldg(iq3s_grid + ((qv0 >> 24) | ((qhb << 5) & 0x100u))), (sv >> 12) & 0x0Fu);
                wp[s][4] = pack_signed_u32(__ldg(iq3s_grid + ((qv1 & 0xFFu) | ((qhb << 4) & 0x100u))), (sv >> 16) & 0x0Fu);
                wp[s][5] = pack_signed_u32(__ldg(iq3s_grid + (((qv1 >> 8) & 0xFFu) | ((qhb << 3) & 0x100u))), (sv >> 20) & 0x0Fu);
                wp[s][6] = pack_signed_u32(__ldg(iq3s_grid + (((qv1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u))), (sv >> 24) & 0x0Fu);
                wp[s][7] = pack_signed_u32(__ldg(iq3s_grid + ((qv1 >> 24) | ((qhb << 1) & 0x100u))), sv >> 28);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq3_xxs(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                            int lane, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        float db[S];
        uint32_t q0[S], q1[S], aux[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 98;
            unsigned d_bits;
            ld_iq_hdr66(blk, ib32, d_bits, q0[s], q1[s]);
            const uint32_t aux32 = ld_u32_h(blk + 66 + 4 * ib32);
            aux[s] = aux32;
            db[s] = __fmul_rn(__fmul_rn(h2f(d_bits), __fadd_rn(0.5f, static_cast<float>(aux32 >> 28))), 0.5f);
        }
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv0 = q0[s], qv1 = q1[s], aux32 = aux[s];
                const uint32_t sn0 = __ldg(ksigns_iq2xs + (aux32 & 127u));
                const uint32_t sn1 = __ldg(ksigns_iq2xs + ((aux32 >> 7) & 127u));
                const uint32_t sn2 = __ldg(ksigns_iq2xs + ((aux32 >> 14) & 127u));
                const uint32_t sn3 = __ldg(ksigns_iq2xs + ((aux32 >> 21) & 127u));
                int isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + (qv0 & 0xFFu)), sn0 & 0x0Fu), xa0.x, 0);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + ((qv0 >> 8) & 0xFFu)), sn0 >> 4), xa0.y, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + ((qv0 >> 16) & 0xFFu)), sn1 & 0x0Fu), xa0.z, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + (qv0 >> 24)), sn1 >> 4), xa0.w, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + (qv1 & 0xFFu)), sn2 & 0x0Fu), xa1.x, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + ((qv1 >> 8) & 0xFFu)), sn2 >> 4), xa1.y, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + ((qv1 >> 16) & 0xFFu)), sn3 & 0x0Fu), xa1.z, isum);
                isum = dp4a_s8(pack_signed_u32(__ldg(iq3xxs_grid + (qv1 >> 24)), sn3 >> 4), xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db[s], da), acc[s][0]);
            }
        } else {
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv0 = q0[s], qv1 = q1[s], aux32 = aux[s];
                const uint32_t sn0 = __ldg(ksigns_iq2xs + (aux32 & 127u));
                const uint32_t sn1 = __ldg(ksigns_iq2xs + ((aux32 >> 7) & 127u));
                const uint32_t sn2 = __ldg(ksigns_iq2xs + ((aux32 >> 14) & 127u));
                const uint32_t sn3 = __ldg(ksigns_iq2xs + ((aux32 >> 21) & 127u));
                wp[s][0] = pack_signed_u32(__ldg(iq3xxs_grid + (qv0 & 0xFFu)), sn0 & 0x0Fu);
                wp[s][1] = pack_signed_u32(__ldg(iq3xxs_grid + ((qv0 >> 8) & 0xFFu)), sn0 >> 4);
                wp[s][2] = pack_signed_u32(__ldg(iq3xxs_grid + ((qv0 >> 16) & 0xFFu)), sn1 & 0x0Fu);
                wp[s][3] = pack_signed_u32(__ldg(iq3xxs_grid + (qv0 >> 24)), sn1 >> 4);
                wp[s][4] = pack_signed_u32(__ldg(iq3xxs_grid + (qv1 & 0xFFu)), sn2 & 0x0Fu);
                wp[s][5] = pack_signed_u32(__ldg(iq3xxs_grid + ((qv1 >> 8) & 0xFFu)), sn2 >> 4);
                wp[s][6] = pack_signed_u32(__ldg(iq3xxs_grid + ((qv1 >> 16) & 0xFFu)), sn3 & 0x0Fu);
                wp[s][7] = pack_signed_u32(__ldg(iq3xxs_grid + (qv1 >> 24)), sn3 >> 4);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq4_xs(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                           int lane, float (&acc)[S][NC]) {
    const int ib = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        float dl[S];
        uint32_t q[S][4];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 136;
            const uint32_t hdr0 = ld_u32(blk);
            const uint32_t scl = ld_u32(blk + 4);
            const unsigned ls = ((scl >> (4 * ib)) & 0x0Fu) | ((((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
            dl[s] = __fmul_rn(h2f(hdr0 & 0xFFFFu), static_cast<float>(static_cast<int>(ls) - 32));
            const char* qp = blk + 8 + 16 * ib;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[s][j] = ld_u32(qp + 4 * j);
        }
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                int w0, w1, w2, w3, w4, w5, w6, w7;
                pack_lut4(q[s][0], kvalues_iq4nl, w0, w4);
                pack_lut4(q[s][1], kvalues_iq4nl, w1, w5);
                pack_lut4(q[s][2], kvalues_iq4nl, w2, w6);
                pack_lut4(q[s][3], kvalues_iq4nl, w3, w7);
                int isum = dp4a_s8(w0, xa0.x, 0);
                isum = dp4a_s8(w1, xa0.y, isum);
                isum = dp4a_s8(w2, xa0.z, isum);
                isum = dp4a_s8(w3, xa0.w, isum);
                isum = dp4a_s8(w4, xa1.x, isum);
                isum = dp4a_s8(w5, xa1.y, isum);
                isum = dp4a_s8(w6, xa1.z, isum);
                isum = dp4a_s8(w7, xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dl[s], da), acc[s][0]);
            }
        } else {
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
#pragma unroll
                for (int j = 0; j < 4; ++j) pack_lut4(q[s][j], kvalues_iq4nl, wp[s][j], wp[s][j + 4]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dl[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq2_xxs(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                            int lane, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        float db[S];
        uint32_t aux0[S], aux1[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 66;
            unsigned d_bits;
            ld_iq_hdr66(blk, ib32, d_bits, aux0[s], aux1[s]);
            db[s] = __fmul_rn(__fmul_rn(h2f(d_bits), __fadd_rn(0.5f, static_cast<float>(aux1[s] >> 28))), 0.25f);
        }
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t a0 = aux0[s], a1 = aux1[s];
                const uint64_t g0 = __ldg(iq2xxs_grid + (a0 & 0xFFu));
                const uint64_t g1 = __ldg(iq2xxs_grid + ((a0 >> 8) & 0xFFu));
                const uint64_t g2 = __ldg(iq2xxs_grid + ((a0 >> 16) & 0xFFu));
                const uint64_t g3 = __ldg(iq2xxs_grid + (a0 >> 24));
                const uint32_t sn0 = __ldg(ksigns_iq2xs + (a1 & 127u));
                const uint32_t sn1 = __ldg(ksigns_iq2xs + ((a1 >> 7) & 127u));
                const uint32_t sn2 = __ldg(ksigns_iq2xs + ((a1 >> 14) & 127u));
                const uint32_t sn3 = __ldg(ksigns_iq2xs + ((a1 >> 21) & 127u));
                int isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g0), sn0 & 0x0Fu), xa0.x, 0);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g0 >> 32), sn0 >> 4), xa0.y, isum);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g1), sn1 & 0x0Fu), xa0.z, isum);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g1 >> 32), sn1 >> 4), xa0.w, isum);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g2), sn2 & 0x0Fu), xa1.x, isum);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g2 >> 32), sn2 >> 4), xa1.y, isum);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g3), sn3 & 0x0Fu), xa1.z, isum);
                isum = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g3 >> 32), sn3 >> 4), xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db[s], da), acc[s][0]);
            }
        } else {
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t a0 = aux0[s], a1 = aux1[s];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = __ldg(iq2xxs_grid + ((a0 >> (8 * l)) & 0xFFu));
                    const uint32_t sn = __ldg(ksigns_iq2xs + ((a1 >> (7 * l)) & 127u));
                    wp[s][2 * l]     = pack_signed_u32(static_cast<uint32_t>(g64), sn & 0x0Fu);
                    wp[s][2 * l + 1] = pack_signed_u32(static_cast<uint32_t>(g64 >> 32), sn >> 4);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq2_xs(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                           int lane, float (&acc)[S][NC]) {
    const int ib32 = lane & 7;
    const int sb_off = lane >> 3;
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib32);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        float db0[S], db1[S];
        uint32_t q0[S], q1[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 74;
            unsigned d_bits;
            ld_iq_hdr66(blk, ib32, d_bits, q0[s], q1[s]);
            const unsigned sc_b = ld_u8(blk + 66 + ib32);
            const float d = h2f(d_bits);
            db0[s] = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b & 0x0Fu))), 0.25f);
            db1[s] = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b >> 4))), 0.25f);
        }
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv0 = q0[s], qv1 = q1[s];
                const uint32_t k0 = qv0 & 0xFFFFu, k1 = qv0 >> 16, k2 = qv1 & 0xFFFFu, k3 = qv1 >> 16;
                const uint64_t g0 = __ldg(iq2xs_grid + (k0 & 511u)), g1 = __ldg(iq2xs_grid + (k1 & 511u));
                const uint64_t g2 = __ldg(iq2xs_grid + (k2 & 511u)), g3 = __ldg(iq2xs_grid + (k3 & 511u));
                const uint32_t sn0 = __ldg(ksigns_iq2xs + (k0 >> 9)), sn1 = __ldg(ksigns_iq2xs + (k1 >> 9));
                const uint32_t sn2 = __ldg(ksigns_iq2xs + (k2 >> 9)), sn3 = __ldg(ksigns_iq2xs + (k3 >> 9));
                int isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g0), sn0 & 0x0Fu), xa0.x, 0);
                isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g0 >> 32), sn0 >> 4), xa0.y, isum0);
                isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g1), sn1 & 0x0Fu), xa0.z, isum0);
                isum0 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g1 >> 32), sn1 >> 4), xa0.w, isum0);
                int isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g2), sn2 & 0x0Fu), xa1.x, 0);
                isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g2 >> 32), sn2 >> 4), xa1.y, isum1);
                isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g3), sn3 & 0x0Fu), xa1.z, isum1);
                isum1 = dp4a_s8(pack_signed_u32(static_cast<uint32_t>(g3 >> 32), sn3 >> 4), xa1.w, isum1);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum0), __fmul_rn(db0[s], da), acc[s][0]);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum1), __fmul_rn(db1[s], da), acc[s][0]);
            }
        } else {
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint32_t qv0 = q0[s], qv1 = q1[s];
                const uint32_t ks[4] = {qv0 & 0xFFFFu, qv0 >> 16, qv1 & 0xFFFFu, qv1 >> 16};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = __ldg(iq2xs_grid + (ks[l] & 511u));
                    const uint32_t sn = __ldg(ksigns_iq2xs + (ks[l] >> 9));
                    wp[s][2 * l]     = pack_signed_u32(static_cast<uint32_t>(g64), sn & 0x0Fu);
                    wp[s][2 * l + 1] = pack_signed_u32(static_cast<uint32_t>(g64 >> 32), sn >> 4);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum0 = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum0 = dp4a_s8(wp[s][1], xa0.y, isum0);
                        isum0 = dp4a_s8(wp[s][2], xa0.z, isum0);
                        isum0 = dp4a_s8(wp[s][3], xa0.w, isum0);
                        int isum1 = dp4a_s8(wp[s][4], xa1.x, 0);
                        isum1 = dp4a_s8(wp[s][5], xa1.y, isum1);
                        isum1 = dp4a_s8(wp[s][6], xa1.z, isum1);
                        isum1 = dp4a_s8(wp[s][7], xa1.w, isum1);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum0), __fmul_rn(db0[s], da), acc[s][c]);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum1), __fmul_rn(db1[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q2_k(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int ib = lane & 7;
    const int sb_off = lane >> 3;
    const int n128 = ib >> 2, sub = ib & 3;
    const unsigned sh = static_cast<unsigned>(2 * sub);
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        int w0[S][4], w1[S][4];
        int sc0[S], sc1[S], m0[S], m1[S];
        float d[S], dmin[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 84;
            const unsigned sc16 = ld_u16(blk + 2 * ib);
            sc0[s] = static_cast<int>(sc16 & 0x0Fu);
            m0[s]  = static_cast<int>((sc16 >> 4) & 0x0Fu);
            sc1[s] = static_cast<int>((sc16 >> 8) & 0x0Fu);
            m1[s]  = static_cast<int>(sc16 >> 12);
            const unsigned dm = ld_u32(blk + 80);
            d[s] = h2f(dm & 0xFFFFu);
            dmin[s] = h2f(dm >> 16);
            const char* q = blk + 16 + 32 * n128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w0[s][i] = static_cast<int>((ld_u32(q + 4 * i) >> sh) & 0x03030303u);
                w1[s][i] = static_cast<int>((ld_u32(q + 16 + 4 * i) >> sh) & 0x03030303u);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
                int qsum0 = dp4a_s8(0x01010101, xa0.x, 0);
                qsum0 = dp4a_s8(0x01010101, xa0.y, qsum0);
                qsum0 = dp4a_s8(0x01010101, xa0.z, qsum0);
                qsum0 = dp4a_s8(0x01010101, xa0.w, qsum0);
                int qsum1 = dp4a_s8(0x01010101, xa1.x, 0);
                qsum1 = dp4a_s8(0x01010101, xa1.y, qsum1);
                qsum1 = dp4a_s8(0x01010101, xa1.z, qsum1);
                qsum1 = dp4a_s8(0x01010101, xa1.w, qsum1);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int s0 = dp4a_s8(w0[s][0], xa0.x, 0);
                    s0 = dp4a_s8(w0[s][1], xa0.y, s0);
                    s0 = dp4a_s8(w0[s][2], xa0.z, s0);
                    s0 = dp4a_s8(w0[s][3], xa0.w, s0);
                    int s1 = dp4a_s8(w1[s][0], xa1.x, 0);
                    s1 = dp4a_s8(w1[s][1], xa1.y, s1);
                    s1 = dp4a_s8(w1[s][2], xa1.z, s1);
                    s1 = dp4a_s8(w1[s][3], xa1.w, s1);
                    acc[s][c] = __fmaf_rn(static_cast<float>(s0 * sc0[s] + s1 * sc1[s]), __fmul_rn(d[s], da), acc[s][c]);
                    acc[s][c] = __fmaf_rn(-static_cast<float>(qsum0 * m0[s] + qsum1 * m1[s]), __fmul_rn(dmin[s], da), acc[s][c]);
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q3_k(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int ib = lane & 7;
    const int sb_off = lane >> 3;
    const int n128 = ib >> 2, sub = ib & 3;
    const unsigned qsh = static_cast<unsigned>(2 * sub);
    const unsigned hbit = static_cast<unsigned>(ib);
    const int sc_lo_off = (ib < 4) ? (96 + 2 * ib) : (96 + 2 * (ib - 4));
    const int sc_hi_off = 104 + 2 * (ib & 1);
    const unsigned hish = static_cast<unsigned>(2 * (ib >> 1));
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + ib);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        int w0[S][4], w1[S][4];
        int sc0[S], sc1[S];
        float d_all[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 110;
            const unsigned lo16 = ld_u16(blk + sc_lo_off);
            const unsigned hi16 = ld_u16(blk + sc_hi_off);
            const unsigned lo0 = (ib < 4) ? (lo16 & 0x0Fu) : ((lo16 >> 4) & 0x0Fu);
            const unsigned lo1 = (ib < 4) ? ((lo16 >> 8) & 0x0Fu) : (lo16 >> 12);
            const unsigned hi0 = (hi16 >> hish) & 3u;
            const unsigned hi1 = ((hi16 >> 8) >> hish) & 3u;
            sc0[s] = static_cast<int>(lo0 | (hi0 << 4)) - 32;
            sc1[s] = static_cast<int>(lo1 | (hi1 << 4)) - 32;
            d_all[s] = h2f(ld_u16(blk + 108));
            const char* q = blk + 32 + 32 * n128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned qw0 = ld_u32_h(q + 4 * i);
                const unsigned hw0 = ld_u32_h(blk + 4 * i);
                w0[s][i] = static_cast<int>(((qw0 >> qsh) & 0x03030303u) | (((~hw0 >> hbit) & 0x01010101u) * 0xFCu));
                const unsigned qw1 = ld_u32_h(q + 16 + 4 * i);
                const unsigned hw1 = ld_u32_h(blk + 16 + 4 * i);
                w1[s][i] = static_cast<int>(((qw1 >> qsh) & 0x03030303u) | (((~hw1 >> hbit) & 0x01010101u) * 0xFCu));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int s0 = dp4a_s8(w0[s][0], xa0.x, 0);
                    s0 = dp4a_s8(w0[s][1], xa0.y, s0);
                    s0 = dp4a_s8(w0[s][2], xa0.z, s0);
                    s0 = dp4a_s8(w0[s][3], xa0.w, s0);
                    int s1 = dp4a_s8(w1[s][0], xa1.x, 0);
                    s1 = dp4a_s8(w1[s][1], xa1.y, s1);
                    s1 = dp4a_s8(w1[s][2], xa1.z, s1);
                    s1 = dp4a_s8(w1[s][3], xa1.w, s1);
                    acc[s][c] = __fmaf_rn(static_cast<float>(s0 * sc0[s] + s1 * sc1[s]), __fmul_rn(d_all[s], da), acc[s][c]);
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q5_k(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, size_t dsz,
                                         int nc, int lane, float (&acc)[S][NC]) {
    const int j = lane & 7;
    const int sb_off = lane >> 3;
    const int g = j >> 1, hh = j & 1;
    const unsigned qsh = hh ? 4u : 0u;
    const unsigned hbit = static_cast<unsigned>(j);
#pragma unroll 1
    for (int sb = sb_off; sb < nb; sb += 4) {
        const size_t blk_i = static_cast<size_t>(8 * sb + j);
        const char* x_blk = xb + blk_i * 32;
        const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
        const size_t s_off = d_off + dsz;
        int wp[S][8];
        float dsc[S], mm[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(sb) * 176;
            const unsigned dm = ld_u32(blk);
            const unsigned sc0 = ld_u32(blk + 4), sc1 = ld_u32(blk + 8), sc2 = ld_u32(blk + 12);
            unsigned sv, mv;
            if (j < 4) {
                sv = (sc0 >> (8 * j)) & 63u;
                mv = (sc1 >> (8 * j)) & 63u;
            } else {
                const int k = j - 4;
                sv = ((sc2 >> (8 * k)) & 15u) | (((sc0 >> (8 * k + 6)) & 3u) << 4);
                mv = ((sc2 >> (8 * k + 4)) & 15u) | (((sc1 >> (8 * k + 6)) & 3u) << 4);
            }
            dsc[s] = __fmul_rn(h2f(dm & 0xFFFFu), static_cast<float>(sv));
            mm[s]  = __fmul_rn(h2f(dm >> 16), static_cast<float>(mv));
            const char* qh = blk + 16;
            const char* ql = blk + 48 + 32 * g;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned qw = ld_u32(ql + 4 * i);
                const unsigned hw = ld_u32(qh + 4 * i);
                wp[s][i] = static_cast<int>(((qw >> qsh) & 0x0F0F0F0Fu) | (((hw >> hbit) & 0x01010101u) << 4));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
                const float sa = ld_f32(xb + c * cs + s_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    float a = acc[s][c];
                    a = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dsc[s], da), a);
                    a = __fmaf_rn(-mm[s], sa, a);
                    acc[s][c] = a;
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_mxfp4(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                          int lane, float (&acc)[S][NC]) {
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const char* x_blk = xb + static_cast<size_t>(b) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(b) * 4;
        if constexpr (NC == 1) {
            float d[S];
            uint32_t q[S][4];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wr[s] + static_cast<size_t>(b) * 17;
                unsigned e;
                ld_mxfp4_blk(blk, e, q[s]);
                d[s] = e8m0_half_dev(e);
            }
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                int w0, w1, w2, w3, w4, w5, w6, w7;
                pack_lut4(q[s][0], kvalues_fp4, w0, w4);
                pack_lut4(q[s][1], kvalues_fp4, w1, w5);
                pack_lut4(q[s][2], kvalues_fp4, w2, w6);
                pack_lut4(q[s][3], kvalues_fp4, w3, w7);
                int isum = dp4a_s8(w0, xa0.x, 0);
                isum = dp4a_s8(w1, xa0.y, isum);
                isum = dp4a_s8(w2, xa0.z, isum);
                isum = dp4a_s8(w3, xa0.w, isum);
                isum = dp4a_s8(w4, xa1.x, isum);
                isum = dp4a_s8(w5, xa1.y, isum);
                isum = dp4a_s8(w6, xa1.z, isum);
                isum = dp4a_s8(w7, xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][0]);
            }
        } else {
            float d[S];
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wr[s] + static_cast<size_t>(b) * 17;
                unsigned e;
                uint32_t qs[4];
                ld_mxfp4_blk(blk, e, qs);
                d[s] = e8m0_half_dev(e);
#pragma unroll
                for (int j = 0; j < 4; ++j) pack_lut4(qs[j], kvalues_fp4, wp[s][j], wp[s][j + 4]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ int pack_q1_4(unsigned bits) {
    const unsigned b = (bits * 0x00204081u) & 0x01010101u;
    return static_cast<int>(__vsub4(b << 1, 0x01010101u));
}

template <int NC, int S>
__device__ __forceinline__ void row_q1_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int n_sb = nb * 4;
#pragma unroll 1
    for (int sb_i = lane; sb_i < n_sb; sb_i += 32) {
        const int b = sb_i >> 2, sb = sb_i & 3;
        const char* x_blk = xb + static_cast<size_t>(sb_i) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(sb_i) * 4;
        if constexpr (NC == 1) {
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wr[s] + static_cast<size_t>(b) * 18;
                const float d = h2f(ld_u16(blk));
                const unsigned qword = ld_u32_h(blk + 2 + 4 * sb);
                int isum = dp4a_s8(pack_q1_4(qword & 0x0Fu), xa0.x, 0);
                isum = dp4a_s8(pack_q1_4((qword >> 4) & 0x0Fu), xa0.y, isum);
                isum = dp4a_s8(pack_q1_4((qword >> 8) & 0x0Fu), xa0.z, isum);
                isum = dp4a_s8(pack_q1_4((qword >> 12) & 0x0Fu), xa0.w, isum);
                isum = dp4a_s8(pack_q1_4((qword >> 16) & 0x0Fu), xa1.x, isum);
                isum = dp4a_s8(pack_q1_4((qword >> 20) & 0x0Fu), xa1.y, isum);
                isum = dp4a_s8(pack_q1_4((qword >> 24) & 0x0Fu), xa1.z, isum);
                isum = dp4a_s8(pack_q1_4(qword >> 28), xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d, da), acc[s][0]);
            }
        } else {
            float d[S];
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wr[s] + static_cast<size_t>(b) * 18;
                d[s] = h2f(ld_u16(blk));
                const unsigned qword = ld_u32_h(blk + 2 + 4 * sb);
#pragma unroll
                for (int byte_i = 0; byte_i < 4; ++byte_i) {
                    const unsigned bits = (qword >> (8 * byte_i)) & 0xFFu;
                    wp[s][2 * byte_i + 0] = pack_q1_4(bits & 0x0Fu);
                    wp[s][2 * byte_i + 1] = pack_q1_4(bits >> 4);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_nvfp4(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                          int lane, float (&acc)[S][NC]) {
    if constexpr (NC <= 2) {
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            uint32_t ds4[S];
#pragma unroll
            for (int s = 0; s < S; ++s) ds4[s] = ld_u32(wr[s] + static_cast<size_t>(b) * 36);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const size_t blk_i = static_cast<size_t>(2 * b + h);
                const char* x_blk = xb + blk_i * 32;
                const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
                int wp[S][8];
                float d0[S], d1[S];
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const uint32_t dh = ds4[s] >> (16 * h);
                    d0[s] = dev_ue4m3_half(dh & 0xFFu);
                    d1[s] = dev_ue4m3_half((dh >> 8) & 0xFFu);
                    const char* q = wr[s] + static_cast<size_t>(b) * 36 + 4 + 16 * h;
                    pack_lut4(ld_u32(q),      kvalues_fp4, wp[s][0], wp[s][2]);
                    pack_lut4(ld_u32(q + 4),  kvalues_fp4, wp[s][1], wp[s][3]);
                    pack_lut4(ld_u32(q + 8),  kvalues_fp4, wp[s][4], wp[s][6]);
                    pack_lut4(ld_u32(q + 12), kvalues_fp4, wp[s][5], wp[s][7]);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) {
                        const int4 xa0 = ld_i32x4(x_blk + c * cs);
                        const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                        const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                        for (int s = 0; s < S; ++s) {
                            int s0 = dp4a_s8(wp[s][0], xa0.x, 0);
                            s0 = dp4a_s8(wp[s][1], xa0.y, s0);
                            s0 = dp4a_s8(wp[s][2], xa0.z, s0);
                            s0 = dp4a_s8(wp[s][3], xa0.w, s0);
                            int s1 = dp4a_s8(wp[s][4], xa1.x, 0);
                            s1 = dp4a_s8(wp[s][5], xa1.y, s1);
                            s1 = dp4a_s8(wp[s][6], xa1.z, s1);
                            s1 = dp4a_s8(wp[s][7], xa1.w, s1);
                            acc[s][c] = __fmaf_rn(static_cast<float>(s0), __fmul_rn(d0[s], da), acc[s][c]);
                            acc[s][c] = __fmaf_rn(static_cast<float>(s1), __fmul_rn(d1[s], da), acc[s][c]);
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const size_t blk_i = static_cast<size_t>(2 * b + h);
                const char* x_blk = xb + blk_i * 32;
                const size_t d_off = static_cast<size_t>(n_in) + blk_i * 4;
#pragma unroll 1
                for (int p = 0; p < 2; ++p) {
                    int wp[S][4];
                    float dp[S];
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        const char* blk = wr[s] + static_cast<size_t>(b) * 36;
                        dp[s] = dev_ue4m3_half(ld_u8(blk + 2 * h + p));
                        const char* q = blk + 4 + 16 * h + 8 * p;
                        pack_lut4(ld_u32(q),     kvalues_fp4, wp[s][0], wp[s][2]);
                        pack_lut4(ld_u32(q + 4), kvalues_fp4, wp[s][1], wp[s][3]);
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            const int4 xa = ld_i32x4(x_blk + c * cs + 16 * p);
                            const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                            for (int s = 0; s < S; ++s) {
                                int isum = dp4a_s8(wp[s][0], xa.x, 0);
                                isum = dp4a_s8(wp[s][1], xa.y, isum);
                                isum = dp4a_s8(wp[s][2], xa.z, isum);
                                isum = dp4a_s8(wp[s][3], xa.w, isum);
                                acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dp[s], da), acc[s][c]);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq4_nl(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                           int lane, float (&acc)[S][NC]) {
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const char* x_blk = xb + static_cast<size_t>(b) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(b) * 4;
        if constexpr (NC == 1) {
            float d[S];
            uint32_t q[S][4];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wr[s] + static_cast<size_t>(b) * 18;
                d[s] = h2f(ld_u16(blk));
                const char* qp = blk + 2;
                const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(qp);
                const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
                const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
                const unsigned w0r = ld_u32(base), w1r = ld_u32(base + 4), w2r = ld_u32(base + 8), w3r = ld_u32(base + 12);
                const unsigned tl = ld_u16(qp + 14);
                q[s][0] = __funnelshift_r(w0r, w1r, sh);
                q[s][1] = __funnelshift_r(w1r, w2r, sh);
                q[s][2] = __funnelshift_r(w2r, w3r, sh);
                q[s][3] = __funnelshift_r(w3r, tl, sh);
            }
            const int4 xa0 = ld_i32x4(x_blk);
            const int4 xa1 = ld_i32x4(x_blk + 16);
            const float da = ld_f32(xb + d_off);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                int w0, w1, w2, w3, w4, w5, w6, w7;
                pack_lut4(q[s][0], kvalues_iq4nl, w0, w4);
                pack_lut4(q[s][1], kvalues_iq4nl, w1, w5);
                pack_lut4(q[s][2], kvalues_iq4nl, w2, w6);
                pack_lut4(q[s][3], kvalues_iq4nl, w3, w7);
                int isum = dp4a_s8(w0, xa0.x, 0);
                isum = dp4a_s8(w1, xa0.y, isum);
                isum = dp4a_s8(w2, xa0.z, isum);
                isum = dp4a_s8(w3, xa0.w, isum);
                isum = dp4a_s8(w4, xa1.x, isum);
                isum = dp4a_s8(w5, xa1.y, isum);
                isum = dp4a_s8(w6, xa1.z, isum);
                isum = dp4a_s8(w7, xa1.w, isum);
                acc[s][0] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][0]);
            }
        } else {
            float d[S];
            int wp[S][8];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wr[s] + static_cast<size_t>(b) * 18;
                d[s] = h2f(ld_u16(blk));
                const char* qp = blk + 2;
                const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(qp);
                const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
                const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
                const unsigned w0r = ld_u32(base), w1r = ld_u32(base + 4), w2r = ld_u32(base + 8), w3r = ld_u32(base + 12);
                const unsigned tl = ld_u16(qp + 14);
                uint32_t qs[4] = {
                    __funnelshift_r(w0r, w1r, sh),
                    __funnelshift_r(w1r, w2r, sh),
                    __funnelshift_r(w2r, w3r, sh),
                    __funnelshift_r(w3r, tl, sh),
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) pack_lut4(qs[j], kvalues_iq4nl, wp[s][j], wp[s][j + 4]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    const int4 xa0 = ld_i32x4(x_blk + c * cs);
                    const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                    const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                        isum = dp4a_s8(wp[s][1], xa0.y, isum);
                        isum = dp4a_s8(wp[s][2], xa0.z, isum);
                        isum = dp4a_s8(wp[s][3], xa0.w, isum);
                        isum = dp4a_s8(wp[s][4], xa1.x, isum);
                        isum = dp4a_s8(wp[s][5], xa1.y, isum);
                        isum = dp4a_s8(wp[s][6], xa1.z, isum);
                        isum = dp4a_s8(wp[s][7], xa1.w, isum);
                        acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][c]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q4_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                         int lane, float (&acc)[S][NC]) {
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const char* x_blk = xb + static_cast<size_t>(b) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(b) * 4;
        float d[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 18;
            d[s] = h2f(ld_u16(blk));
            const unsigned char* q = reinterpret_cast<const unsigned char*>(blk + 2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned q0 = q[4 * j + 0], q1 = q[4 * j + 1], q2 = q[4 * j + 2], q3 = q[4 * j + 3];
                wp[s][j]     = static_cast<int>(static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q0 & 15u) - 8)) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q1 & 15u) - 8)) << 8) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q2 & 15u) - 8)) << 16) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q3 & 15u) - 8)) << 24));
                wp[s][j + 4] = static_cast<int>(static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q0 >> 4) - 8)) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q1 >> 4) - 8)) << 8) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q2 >> 4) - 8)) << 16) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>(q3 >> 4) - 8)) << 24));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][c]);
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q4_1(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, size_t dsz,
                                         int nc, int lane, float (&acc)[S][NC]) {
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const char* x_blk = xb + static_cast<size_t>(b) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(b) * 4;
        float d[S], m[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 20;
            d[s] = h2f(ld_u16(blk));
            m[s] = h2f(ld_u16(blk + 2));
            const unsigned char* q = reinterpret_cast<const unsigned char*>(blk + 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned q0 = q[4 * j + 0], q1 = q[4 * j + 1], q2 = q[4 * j + 2], q3 = q[4 * j + 3];
                wp[s][j]     = static_cast<int>((q0 & 15u) | ((q1 & 15u) << 8) | ((q2 & 15u) << 16) | ((q3 & 15u) << 24));
                wp[s][j + 4] = static_cast<int>((q0 >> 4)  | ((q1 >> 4)  << 8) | ((q2 >> 4)  << 16) | ((q3 >> 4)  << 24));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
                const float sa = ld_f32(xb + c * cs + d_off + dsz);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), __fmaf_rn(m[s], sa, acc[s][c]));
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q5_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                         int lane, float (&acc)[S][NC]) {
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const char* x_blk = xb + static_cast<size_t>(b) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(b) * 4;
        float d[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 22;
            d[s] = h2f(ld_u16(blk));
            const unsigned qh = static_cast<unsigned>(ld_u16(blk + 2)) | (static_cast<unsigned>(ld_u16(blk + 4)) << 16);
            const unsigned char* q = reinterpret_cast<const unsigned char*>(blk + 6);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int j0 = 4 * j;
                const unsigned q0 = q[j0 + 0], q1 = q[j0 + 1], q2 = q[j0 + 2], q3 = q[j0 + 3];
                const int l0 = (static_cast<int>(q0 & 15u) | (static_cast<int>((qh >> (j0 + 0)) & 1u) << 4)) - 16;
                const int l1 = (static_cast<int>(q1 & 15u) | (static_cast<int>((qh >> (j0 + 1)) & 1u) << 4)) - 16;
                const int l2 = (static_cast<int>(q2 & 15u) | (static_cast<int>((qh >> (j0 + 2)) & 1u) << 4)) - 16;
                const int l3 = (static_cast<int>(q3 & 15u) | (static_cast<int>((qh >> (j0 + 3)) & 1u) << 4)) - 16;
                const int h0 = (static_cast<int>(q0 >> 4)  | (static_cast<int>((qh >> (j0 + 16)) & 1u) << 4)) - 16;
                const int h1 = (static_cast<int>(q1 >> 4)  | (static_cast<int>((qh >> (j0 + 17)) & 1u) << 4)) - 16;
                const int h2 = (static_cast<int>(q2 >> 4)  | (static_cast<int>((qh >> (j0 + 18)) & 1u) << 4)) - 16;
                const int h3 = (static_cast<int>(q3 >> 4)  | (static_cast<int>((qh >> (j0 + 19)) & 1u) << 4)) - 16;
                wp[s][j]     = static_cast<int>(static_cast<unsigned>(static_cast<uint8_t>(l0)) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(l1)) << 8) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(l2)) << 16) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(l3)) << 24));
                wp[s][j + 4] = static_cast<int>(static_cast<unsigned>(static_cast<uint8_t>(h0)) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(h1)) << 8) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(h2)) << 16) |
                                                (static_cast<unsigned>(static_cast<uint8_t>(h3)) << 24));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][c]);
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q5_1(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, size_t dsz,
                                         int nc, int lane, float (&acc)[S][NC]) {
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const char* x_blk = xb + static_cast<size_t>(b) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(b) * 4;
        float d[S], m[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 24;
            d[s] = h2f(ld_u16(blk));
            m[s] = h2f(ld_u16(blk + 2));
            const unsigned qh = static_cast<unsigned>(ld_u16(blk + 4)) | (static_cast<unsigned>(ld_u16(blk + 6)) << 16);
            const unsigned char* q = reinterpret_cast<const unsigned char*>(blk + 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int j0 = 4 * j;
                const unsigned q0 = q[j0 + 0], q1 = q[j0 + 1], q2 = q[j0 + 2], q3 = q[j0 + 3];
                const unsigned l0 = (q0 & 15u) | (((qh >> (j0 + 0)) & 1u) << 4);
                const unsigned l1 = (q1 & 15u) | (((qh >> (j0 + 1)) & 1u) << 4);
                const unsigned l2 = (q2 & 15u) | (((qh >> (j0 + 2)) & 1u) << 4);
                const unsigned l3 = (q3 & 15u) | (((qh >> (j0 + 3)) & 1u) << 4);
                const unsigned h0 = (q0 >> 4)  | (((qh >> (j0 + 16)) & 1u) << 4);
                const unsigned h1 = (q1 >> 4)  | (((qh >> (j0 + 17)) & 1u) << 4);
                const unsigned h2 = (q2 >> 4)  | (((qh >> (j0 + 18)) & 1u) << 4);
                const unsigned h3 = (q3 >> 4)  | (((qh >> (j0 + 19)) & 1u) << 4);
                wp[s][j]     = static_cast<int>(l0 | (l1 << 8) | (l2 << 16) | (l3 << 24));
                wp[s][j + 4] = static_cast<int>(h0 | (h1 << 8) | (h2 << 16) | (h3 << 24));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
                const float sa = ld_f32(xb + c * cs + d_off + dsz);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), __fmaf_rn(m[s], sa, acc[s][c]));
                }
            }
        }
    }
}

__device__ __forceinline__ int pack_iq1_4(uint32_t g4, int delta8) {
    const int v0 = 8 * (static_cast<int>((g4 >> 0) & 0x0Fu) - 1) + delta8;
    const int v1 = 8 * (static_cast<int>((g4 >> 8) & 0x0Fu) - 1) + delta8;
    const int v2 = 8 * (static_cast<int>((g4 >> 16) & 0x0Fu) - 1) + delta8;
    const int v3 = 8 * (static_cast<int>((g4 >> 24) & 0x0Fu) - 1) + delta8;
    return static_cast<int>(static_cast<unsigned>(static_cast<uint8_t>(v0)) |
                            (static_cast<unsigned>(static_cast<uint8_t>(v1)) << 8) |
                            (static_cast<unsigned>(static_cast<uint8_t>(v2)) << 16) |
                            (static_cast<unsigned>(static_cast<uint8_t>(v3)) << 24));
}

template <int NC, int S>
__device__ __forceinline__ void row_iq1_s(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                          int lane, float (&acc)[S][NC]) {
    const int n_sb = nb * 8;
#pragma unroll 1
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3, ib = sb & 7;
        const char* x_blk = xb + static_cast<size_t>(sb) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(sb) * 4;
        float dl[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 50;
            const float d = h2f(ld_u16(blk));
            const unsigned qh = ld_u16(blk + 34 + 2 * ib);
            dl[s] = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((qh >> 12) & 7u) + 1)), 0.125f);
            const int delta8 = (qh & 0x8000u) ? -1 : 1;
            const unsigned char* qs = reinterpret_cast<const unsigned char*>(blk + 2 + 4 * ib);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned idx = static_cast<unsigned>(qs[l]) | (((qh >> (3 * l)) & 7u) << 8);
                const uint32_t g32 = __ldg(iq1s_grid_gpu + idx);
                wp[s][2 * l + 0] = pack_iq1_4(g32 & 0x0F0F0F0Fu, delta8);
                wp[s][2 * l + 1] = pack_iq1_4((g32 >> 4) & 0x0F0F0F0Fu, delta8);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(dl[s], da), acc[s][c]);
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_iq1_m(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                          int lane, float (&acc)[S][NC]) {
    const int n_sb = nb * 8;
#pragma unroll 1
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 3, ib = sb & 7;
        const char* x_blk = xb + static_cast<size_t>(sb) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(sb) * 4;
        float dl1[S], dl2[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 56;
            const unsigned sc0 = ld_u16(blk + 48), sc1 = ld_u16(blk + 50), sc2 = ld_u16(blk + 52), sc3 = ld_u16(blk + 54);
            const unsigned d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
            const float d = h2f(static_cast<uint16_t>(d16));
            const unsigned scw = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            dl1[s] = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((scw >> (6 * (ib & 1) + 0)) & 7u) + 1)), 0.125f);
            dl2[s] = __fmul_rn(__fmul_rn(d, static_cast<float>(2 * ((scw >> (6 * (ib & 1) + 3)) & 7u) + 1)), 0.125f);
            const unsigned qh0 = ld_u8(blk + 32 + 2 * ib), qh1 = ld_u8(blk + 32 + 2 * ib + 1);
            const unsigned char* qs = reinterpret_cast<const unsigned char*>(blk + 4 * ib);
            const unsigned idx[4] = {
                static_cast<unsigned>(qs[0]) | ((qh0 << 8) & 0x700u),
                static_cast<unsigned>(qs[1]) | ((qh0 << 4) & 0x700u),
                static_cast<unsigned>(qs[2]) | ((qh1 << 8) & 0x700u),
                static_cast<unsigned>(qs[3]) | ((qh1 << 4) & 0x700u),
            };
            const int d8[4] = {(qh0 & 0x08u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
                               (qh1 & 0x08u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g32 = __ldg(iq1s_grid_gpu + idx[l]);
                wp[s][2 * l + 0] = pack_iq1_4(g32 & 0x0F0F0F0Fu, d8[l]);
                wp[s][2 * l + 1] = pack_iq1_4((g32 >> 4) & 0x0F0F0F0Fu, d8[l]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int is0 = dp4a_s8(wp[s][0], xa0.x, 0);
                    is0 = dp4a_s8(wp[s][1], xa0.y, is0);
                    is0 = dp4a_s8(wp[s][2], xa0.z, is0);
                    is0 = dp4a_s8(wp[s][3], xa0.w, is0);
                    int is1 = dp4a_s8(wp[s][4], xa1.x, 0);
                    is1 = dp4a_s8(wp[s][5], xa1.y, is1);
                    is1 = dp4a_s8(wp[s][6], xa1.z, is1);
                    is1 = dp4a_s8(wp[s][7], xa1.w, is1);
                    acc[s][c] = __fmaf_rn(static_cast<float>(is0), __fmul_rn(dl1[s], da),
                                          __fmaf_rn(static_cast<float>(is1), __fmul_rn(dl2[s], da), acc[s][c]));
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q2_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int n_in, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int n_sb = nb * 2;
#pragma unroll 1
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 1, h = sb & 1;
        const char* x_blk = xb + static_cast<size_t>(sb) * 32;
        const size_t d_off = static_cast<size_t>(n_in) + static_cast<size_t>(sb) * 4;
        float d[S];
        int wp[S][8];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* blk = wr[s] + static_cast<size_t>(b) * 18;
            d[s] = h2f(ld_u16(blk));
            const unsigned char* q = reinterpret_cast<const unsigned char*>(blk + 2 + 8 * h);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned qb = q[j];
                wp[s][j] = static_cast<int>(
                    static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>((qb >> 0) & 3u) - 1)) |
                    (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>((qb >> 2) & 3u) - 1)) << 8) |
                    (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>((qb >> 4) & 3u) - 1)) << 16) |
                    (static_cast<unsigned>(static_cast<uint8_t>(static_cast<int>((qb >> 6) & 3u) - 1)) << 24));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const int4 xa0 = ld_i32x4(x_blk + c * cs);
                const int4 xa1 = ld_i32x4(x_blk + c * cs + 16);
                const float da = ld_f32(xb + c * cs + d_off);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    int isum = dp4a_s8(wp[s][0], xa0.x, 0);
                    isum = dp4a_s8(wp[s][1], xa0.y, isum);
                    isum = dp4a_s8(wp[s][2], xa0.z, isum);
                    isum = dp4a_s8(wp[s][3], xa0.w, isum);
                    isum = dp4a_s8(wp[s][4], xa1.x, isum);
                    isum = dp4a_s8(wp[s][5], xa1.y, isum);
                    isum = dp4a_s8(wp[s][6], xa1.z, isum);
                    isum = dp4a_s8(wp[s][7], xa1.w, isum);
                    acc[s][c] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(d[s], da), acc[s][c]);
                }
            }
        }
    }
}

template <int T, int NC, int S>
__device__ __forceinline__ void row_dot(const char* const (&wr)[S], int n_in, size_t dsz, const char* xb, size_t cs, int nc,
                                        int lane, float (&acc)[S][NC]) {
    if constexpr (T == kTypeQ8_0) row_q8_0<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ4_0) row_q4_0<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ4_1) row_q4_1<NC, S>(wr, n_in / 32, xb, cs, n_in, dsz, nc, lane, acc);
    else if constexpr (T == kTypeQ5_0) row_q5_0<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ5_1) row_q5_1<NC, S>(wr, n_in / 32, xb, cs, n_in, dsz, nc, lane, acc);
    else if constexpr (T == kTypeQ4_K) row_q4_k<NC, S>(wr, n_in / 256, xb, cs, n_in, dsz, nc, lane, acc);
    else if constexpr (T == kTypeQ2_K) row_q2_k<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ3_K) row_q3_k<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ5_K) row_q5_k<NC, S>(wr, n_in / 256, xb, cs, n_in, dsz, nc, lane, acc);
    else if constexpr (T == kTypeIQ2_XXS) row_iq2_xxs<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ2_XS) row_iq2_xs<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ3_XXS) row_iq3_xxs<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ1_S) row_iq1_s<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ4_NL) row_iq4_nl<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ3_S) row_iq3_s<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ2_S) row_iq2_s<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ4_XS) row_iq4_xs<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeIQ1_M) row_iq1_m<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeMXFP4) row_mxfp4<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeNVFP4) row_nvfp4<NC, S>(wr, n_in / 64, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ1_0) row_q1_0<NC, S>(wr, n_in / 128, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ2_0) row_q2_0<NC, S>(wr, n_in / 64, xb, cs, n_in, nc, lane, acc);
    else row_q6_k<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
}

__device__ __forceinline__ float butterfly1(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

struct DArgs {
    const char* w0;
    size_t ws0;
    const char* w1;  // pair: the second matrix
    size_t ws1;
    const int32_t* idx;  // group -> matrix; null = identity; negative = skip
    const char* x;
    size_t xs;     // bytes between groups (mode 0) or entries (mode 1)
    size_t rowb;   // bytes of one activation column
    size_t dsz;    // bytes between the d and s arrays of a column
    float* y0;
    float* y1;
    int n_in, n_out, ncols, items, n_group;
};

/// MODE 0: item = (group, chunk of NC columns of that group). MODE 1 (window): item = entry; the entry leads a run of
/// up to NC consecutive entries with the same matrix index, which share the weight loads.
/// R rows a warp; PAIR adds the same rows of the second matrix.
template <int T, int NC, bool PAIR, int MODE, int R>
__global__ void __launch_bounds__(kBlockThreads, (PAIR && NC >= 4) ? 5 : 1) mv_kernel(const DArgs a) {
    own_pdl_trigger();
    constexpr int S = PAIR ? 2 * R : R;
    const int lane = threadIdx.x & 31;
    // MODE 0: the column chunks of one row block are ADJACENT blocks (the fastest grid index), so that two chunks reading the
    // same weight rows run together and the second read is served by the L2 instead of DRAM
    const int nchunk = (a.ncols + NC - 1) / NC;
    const int chunk = MODE == 0 ? static_cast<int>(blockIdx.x % nchunk) : 0;
    const int rblk = MODE == 0 ? static_cast<int>(blockIdx.x / nchunk) : static_cast<int>(blockIdx.x);
    const int row0 = (rblk * kWarpsPerBlock + (threadIdx.x >> 5)) * R;
    if (row0 >= a.n_out) return;
    constexpr size_t kBlk = WType<T>::kBlockBytes;
    const size_t wrow_bytes = (size_t) (a.n_in / WType<T>::kBlockElems) * kBlk;
    own_pdl_wait();
    for (int item = blockIdx.y; item < a.items; item += gridDim.y) {
        int g, nc;
        const char* xb;
        size_t cs;
        size_t yoff;
        if (MODE == 0) {
            g = item;
            const int c0 = chunk * NC;
            nc = min(NC, a.ncols - c0);
            xb = a.x + (size_t) g * a.xs + (size_t) c0 * a.rowb;
            cs = a.rowb;
            yoff = ((size_t) g * a.ncols + c0) * (size_t) a.n_out;
        } else {
            g = item;
            const int id = a.idx[g];
            if (id < 0) continue;
            int pos = 0;
            while (g - 1 - pos >= 0 && a.idx[g - 1 - pos] == id) ++pos;
            if (pos % NC != 0) continue;
            nc = 1;
            while (nc < NC && g + nc < a.n_group && a.idx[g + nc] == id) ++nc;
            xb = a.x + (size_t) g * a.xs;
            cs = a.xs;
            yoff = (size_t) g * (size_t) a.n_out;
        }
        const int mi = a.idx != nullptr ? a.idx[g] : g;
        if (mi < 0) continue;
        const char* wr[S];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t rr = (size_t) min(row0 + r, a.n_out - 1) * wrow_bytes;   // a row past the end repeats the last
            wr[r] = a.w0 + (size_t) mi * a.ws0 + rr;
            if constexpr (PAIR) wr[R + r] = a.w1 + (size_t) mi * a.ws1 + rr;
        }
        float acc[S][NC];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = 0.0f;
        row_dot<T, NC, S>(wr, a.n_in, a.dsz, xb, cs, nc, lane, acc);
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = butterfly1(acc[s][j]);
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const int row = row0 + (s % R);
                float* y = (PAIR && s >= R) ? a.y1 : a.y0;
                if (row < a.n_out) {
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        if (j < nc) y[yoff + (size_t) j * a.n_out + row] = acc[s][j];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fused gate + up + SwiGLU + Rule-E activation quantisation (0-ULP bit-exact with mmvq_pair + swiglu_quantize_act)
// ---------------------------------------------------------------------------------------------------------------
constexpr int kGuWarps = 8;
constexpr int kGuThreads = 32 * kGuWarps;

struct GuSwigluArgs {
    const char* wg;
    size_t wsg;
    const char* wu;
    size_t wsu;
    const int32_t* idx;
    const char* x;
    size_t xs;
    size_t rowb;
    size_t dsz;
    char* y_q8;
    size_t out_rowb;
    size_t out_dsz;
    float clamp;
    int n_in, n_out, ncols, items, n_group;
};

/// Each threadblock owns one 32-row output block (`blk32 * 32 .. +31`), computes gate & up with the exact
/// `row_dot` + `butterfly1` reduction contract, applies SwiGLU (+ optional clamp) into shared memory `s_h[NC][32]`,
/// and cooperatively Rule-E quantises each active column `j < nc` straight into `y_q8`. Requires `n_out % 32 == 0`.
template <int T, int NC, int MODE, int R>
__global__ void __launch_bounds__(kGuThreads, 1) mv_gu_swiglu_kernel(const GuSwigluArgs a) {
    own_pdl_trigger();
    __shared__ float s_h[NC][32];
    constexpr int S = 2 * R;
    constexpr int kPasses = 32 / (kGuWarps * R);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nchunk = (a.ncols + NC - 1) / NC;
    const int chunk = MODE == 0 ? static_cast<int>(blockIdx.x % nchunk) : 0;
    const int blk32 = MODE == 0 ? static_cast<int>(blockIdx.x / nchunk) : static_cast<int>(blockIdx.x);
    const int row_base = blk32 * 32;
    if (row_base >= a.n_out) return;
    constexpr size_t kBlk = WType<T>::kBlockBytes;
    const size_t wrow_bytes = static_cast<size_t>(a.n_in / WType<T>::kBlockElems) * kBlk;
    const bool clamp_on = a.clamp > 0.0f;
    own_pdl_wait();

    for (int item = blockIdx.y; item < a.items; item += gridDim.y) {
        int g, nc;
        const char* xb;
        size_t cs;
        size_t out_col_base;
        if (MODE == 0) {
            g = item;
            const int c0 = chunk * NC;
            nc = min(NC, a.ncols - c0);
            xb = a.x + static_cast<size_t>(g) * a.xs + static_cast<size_t>(c0) * a.rowb;
            cs = a.rowb;
            out_col_base = static_cast<size_t>(g) * a.ncols + c0;
        } else {
            g = item;
            const int id = a.idx[g];
            if (id < 0) continue;
            int pos = 0;
            while (g - 1 - pos >= 0 && a.idx[g - 1 - pos] == id) ++pos;
            if (pos % NC != 0) continue;
            nc = 1;
            while (nc < NC && g + nc < a.n_group && a.idx[g + nc] == id) ++nc;
            xb = a.x + static_cast<size_t>(g) * a.xs;
            cs = a.xs;
            out_col_base = static_cast<size_t>(g);
        }
        const int mi = a.idx != nullptr ? a.idx[g] : g;
        if (mi < 0) continue;

#pragma unroll 1
        for (int pass = 0; pass < kPasses; ++pass) {
            const int local_row0 = pass * (kGuWarps * R) + warp * R;
            const int row0 = row_base + local_row0;
            const char* wr[S];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t rr = static_cast<size_t>(row0 + r) * wrow_bytes;
                wr[r] = a.wg + static_cast<size_t>(mi) * a.wsg + rr;
                wr[R + r] = a.wu + static_cast<size_t>(mi) * a.wsu + rr;
            }
            float acc[S][NC];
#pragma unroll
            for (int s = 0; s < S; ++s)
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[s][j] = 0.0f;
            row_dot<T, NC, S>(wr, a.n_in, a.dsz, xb, cs, nc, lane, acc);
#pragma unroll
            for (int s = 0; s < S; ++s)
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[s][j] = butterfly1(acc[s][j]);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            float gv = acc[r][j];
                            float uv = acc[R + r][j];
                            if (clamp_on) {
                                gv = fminf(gv, a.clamp);
                                uv = fminf(fmaxf(uv, -a.clamp), a.clamp);
                            }
                            s_h[j][local_row0 + r] = __fmul_rn(own_silu(gv), uv);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (warp < nc) {
            const float v = s_h[warp][lane];
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const bool live = amax >= kActFlush;
            const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
            float rq = round_half_away_dev(__fmul_rn(v, id));
            rq = fminf(127.0f, fmaxf(-127.0f, rq));
            const int qi = static_cast<int>(rq);
            char* col = a.y_q8 + (out_col_base + static_cast<size_t>(warp)) * a.out_rowb;
            col[static_cast<size_t>(blk32) * 32 + lane] = static_cast<char>(static_cast<int8_t>(qi));
            int sum_q = qi;
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 16);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 8);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 4);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 2);
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 1);
            if (lane == 0) {
                const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                reinterpret_cast<float*>(col + a.n_out)[blk32] = d;
                reinterpret_cast<float*>(col + a.n_out + a.out_dsz)[blk32] = __fmul_rn(d, static_cast<float>(sum_q));
            }
        }
        __syncthreads();
    }
}

template <int T, int NC, int MODE>
void launch_gu_swiglu_nc(const GuSwigluArgs& a, int cap, cudaStream_t s) {
    constexpr int R = (NC <= 2 && T != kTypeQ8_0) ? 2 : 1;
    const int nchunk = MODE == 0 ? (a.ncols + NC - 1) / NC : 1;
    const dim3 grid(static_cast<unsigned>((a.n_out / 32) * nchunk),
                    static_cast<unsigned>(std::max(1, std::min(a.items, std::min(cap, kMaxGridY)))), 1);
    own_launch_pdl(mv_gu_swiglu_kernel<T, NC, MODE, R>, grid, dim3(kGuThreads), 0, s, a);
}

template <int T, int MODE>
void launch_gu_swiglu_t(int nc_max, const GuSwigluArgs& a, int cap, cudaStream_t s) {
    if (nc_max <= 1) launch_gu_swiglu_nc<T, 1, MODE>(a, cap, s);
    else if (nc_max <= 2) launch_gu_swiglu_nc<T, 2, MODE>(a, cap, s);
    else if (nc_max <= 4) launch_gu_swiglu_nc<T, 4, MODE>(a, cap, s);
    else launch_gu_swiglu_nc<T, 8, MODE>(a, cap, s);
}

template <int MODE>
bool launch_gu_swiglu_type(int type, int nc_max, const GuSwigluArgs& a, int cap, cudaStream_t s) {
    switch (type) {
        case kTypeQ4_0:    launch_gu_swiglu_t<kTypeQ4_0, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ4_1:    launch_gu_swiglu_t<kTypeQ4_1, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ5_0:    launch_gu_swiglu_t<kTypeQ5_0, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ5_1:    launch_gu_swiglu_t<kTypeQ5_1, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ8_0:    launch_gu_swiglu_t<kTypeQ8_0, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ2_K:    launch_gu_swiglu_t<kTypeQ2_K, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ3_K:    launch_gu_swiglu_t<kTypeQ3_K, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ4_K:    launch_gu_swiglu_t<kTypeQ4_K, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ5_K:    launch_gu_swiglu_t<kTypeQ5_K, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ6_K:    launch_gu_swiglu_t<kTypeQ6_K, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ2_XXS: launch_gu_swiglu_t<kTypeIQ2_XXS, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ2_XS:  launch_gu_swiglu_t<kTypeIQ2_XS, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ3_XXS: launch_gu_swiglu_t<kTypeIQ3_XXS, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ1_S:   launch_gu_swiglu_t<kTypeIQ1_S, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ4_NL:  launch_gu_swiglu_t<kTypeIQ4_NL, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ3_S:   launch_gu_swiglu_t<kTypeIQ3_S, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ2_S:   launch_gu_swiglu_t<kTypeIQ2_S, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ4_XS:  launch_gu_swiglu_t<kTypeIQ4_XS, MODE>(nc_max, a, cap, s); return true;
        case kTypeIQ1_M:   launch_gu_swiglu_t<kTypeIQ1_M, MODE>(nc_max, a, cap, s); return true;
        case kTypeMXFP4:   launch_gu_swiglu_t<kTypeMXFP4, MODE>(nc_max, a, cap, s); return true;
        case kTypeNVFP4:   launch_gu_swiglu_t<kTypeNVFP4, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ1_0:    launch_gu_swiglu_t<kTypeQ1_0, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ2_0:    launch_gu_swiglu_t<kTypeQ2_0, MODE>(nc_max, a, cap, s); return true;
        default: return false;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(64, 8) q8_1col_nw2_k(
    const char* __restrict__ w0, const char* __restrict__ x, float* __restrict__ y0, int K, int N)
{
    constexpr int R = 2;
    const int lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 2 + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    const int nb = K / 32;
    const size_t rb = static_cast<size_t>(nb) * 34;
    const char* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w0 + static_cast<size_t>(min(row0 + r, N - 1)) * rb;
    float acc[R][1] = {{0.0f}, {0.0f}};
    row_q8_0<1, R>(wr, nb, x, 0, K, 1, lane, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = butterfly1(acc[r][0]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) if (row0 + r < N) y0[row0 + r] = acc[r][0];
    }
}

/// 0-ULP fused dual-matrix single-token Q8_0 GEMV (e.g., attn_q_a [1024] + attn_kv_a [576] = 1600 rows).
/// Requires n_out0 % 2 == 0 so every warp stays cleanly inside either w0 or w1 (zero warp divergence, 0-ULP vs 2x q8_1col_nw2_k).
__global__ void __launch_bounds__(64, 8) q8_1col_dual_nw2_k(
    const char* __restrict__ w0, const char* __restrict__ w1, const char* __restrict__ x,
    float* __restrict__ y0, float* __restrict__ y1, int K, int N0, int N1)
{
    constexpr int R = 2;
    const int lane = threadIdx.x & 31;
    const int row_all = (static_cast<int>(blockIdx.x) * 2 + (threadIdx.x >> 5)) * R;
    if (row_all >= N0 + N1) return;
    const bool is1 = (row_all >= N0);
    const char* w = is1 ? w1 : w0;
    float* y = is1 ? y1 : y0;
    const int row0 = is1 ? (row_all - N0) : row_all;
    const int N = is1 ? N1 : N0;
    const int nb = K / 32;
    const size_t rb = static_cast<size_t>(nb) * 34;
    const char* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w + static_cast<size_t>(min(row0 + r, N - 1)) * rb;
    float acc[R][1] = {{0.0f}, {0.0f}};
    row_q8_0<1, R>(wr, nb, x, 0, K, 1, lane, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = butterfly1(acc[r][0]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) if (row0 + r < N) y[row0 + r] = acc[r][0];
    }
}

__global__ void __launch_bounds__(64, 8) q8_1col_pair_nw2_k(
    const char* __restrict__ w0, const char* __restrict__ w1, const char* __restrict__ x,
    float* __restrict__ y0, float* __restrict__ y1, int K, int N)
{
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 2 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nb = K / 32;
    const size_t rb = static_cast<size_t>(nb) * 34;
    const size_t off = static_cast<size_t>(row) * rb;
    const char* wr[2] = {w0 + off, w1 + off};
    float acc[2][1] = {{0.0f}, {0.0f}};
    row_q8_0<1, 2>(wr, nb, x, 0, K, 1, lane, acc);
    const float v0 = butterfly1(acc[0][0]);
    const float v1 = butterfly1(acc[1][0]);
    if (lane == 0) {
        y0[row] = v0;
        y1[row] = v1;
    }
}

/// Dedicated 0-ULP sub-warp Q8_0 grouped GEMV for K == 192 (attn_k_b: 6 Q8_0 blocks, 16 lanes/row = 2x lane util!).
__global__ void __launch_bounds__(128, 8) q8_k192_grouped_k(
    const char* __restrict__ w0, size_t ws0, const char* __restrict__ x, size_t xs,
    float* __restrict__ y0, int N, int items)
{
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 4;          // 0 or 1 (2 rows per warp!)
    const int sl = lane & 15;           // 0..15
    const int bl = sl >> 1;             // 0..7 (only 0..5 active for K=192)
    const int part = sl & 1;            // 0 or 1 (16 bytes each)
    const int row = (static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5)) * 2 + sub;
    if (row >= N) return;
    constexpr int K = 192;
    constexpr size_t rb = 6u * 34u;
    for (int g = static_cast<int>(blockIdx.y); g < items; g += static_cast<int>(gridDim.y)) {
        float acc = 0.0f;
        if (bl < 6) {
            const char* xb = x + static_cast<size_t>(g) * xs;
            const char* wr[1] = {w0 + static_cast<size_t>(g) * ws0 + static_cast<size_t>(row) * rb};
            Q8Tile<1, 1> t;
            q8_load<1, 1>(t, wr, xb, 0, K, 1, bl, part);
            int sum = dp4a_s8(static_cast<int>(t.v[0][0]), t.a[0].x, 0);
            sum = dp4a_s8(static_cast<int>(t.v[0][1]), t.a[0].y, sum);
            sum = dp4a_s8(static_cast<int>(t.v[0][2]), t.a[0].z, sum);
            sum = dp4a_s8(static_cast<int>(t.v[0][3]), t.a[0].w, sum);
            acc = __fmul_rn(static_cast<float>(sum), __fmul_rn(t.dw[0], t.da[0]));
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (sl == 0) y0[static_cast<size_t>(g) * static_cast<size_t>(N) + row] = acc;
    }
}

/// Dedicated 0-ULP single-pass Q8_0 grouped GEMV for K == 512 (attn_v_b: 16 Q8_0 blocks, zero loop overhead!).
__global__ void __launch_bounds__(64, 8) q8_k512_grouped_k(
    const char* __restrict__ w0, size_t ws0, const char* __restrict__ x, size_t xs,
    float* __restrict__ y0, int N, int items)
{
    constexpr int R = 2;
    const int lane = threadIdx.x & 31;
    const int bl = lane >> 1;           // 0..15 (exact 16 Q8_0 blocks = 512!)
    const int part = lane & 1;
    const int row0 = (static_cast<int>(blockIdx.x) * 2 + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    constexpr int K = 512;
    constexpr size_t rb = 16u * 34u;
    for (int g = static_cast<int>(blockIdx.y); g < items; g += static_cast<int>(gridDim.y)) {
        const char* xb = x + static_cast<size_t>(g) * xs;
        const char* wbase = w0 + static_cast<size_t>(g) * ws0;
        const char* wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = wbase + static_cast<size_t>(min(row0 + r, N - 1)) * rb;
        Q8Tile<1, R> t;
        q8_load<1, R>(t, wr, xb, 0, K, 1, bl, part);
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int sum = dp4a_s8(static_cast<int>(t.v[r][0]), t.a[0].x, 0);
            sum = dp4a_s8(static_cast<int>(t.v[r][1]), t.a[0].y, sum);
            sum = dp4a_s8(static_cast<int>(t.v[r][2]), t.a[0].z, sum);
            sum = dp4a_s8(static_cast<int>(t.v[r][3]), t.a[0].w, sum);
            acc[r] = butterfly1(__fmul_rn(static_cast<float>(sum), __fmul_rn(t.dw[r], t.da[0])));
        }
        if (lane == 0) {
            const size_t yoff = static_cast<size_t>(g) * static_cast<size_t>(N);
#pragma unroll
            for (int r = 0; r < R; ++r) if (row0 + r < N) y0[yoff + row0 + r] = acc[r];
        }
    }
}

template <int T, int NC, bool PAIR, int MODE, int R>
void launch(const DArgs& a, int grid_y_cap, cudaStream_t s) {
    const int cap = std::min(grid_y_cap, kMaxGridY);
    const int rows_per_block = kWarpsPerBlock * R;
    const int nchunk = MODE == 0 ? (a.ncols + NC - 1) / NC : 1;
    const dim3 grid((unsigned) (((a.n_out + rows_per_block - 1) / rows_per_block) * nchunk), (unsigned) std::max(1, std::min(a.items, cap)), 1);
    own_launch_pdl(mv_kernel<T, NC, PAIR, MODE, R>, grid, dim3(kBlockThreads), 0, s, a);
}

/// R rows a warp amortise the activation loads (the L1 wavefronts that bound the multi-column kernels) over R rows of
/// weights. R never changes a bit of the result (every row has its own accumulators and the same order), so it is
/// picked from the launch size: up to RMAX, fewer when the launch would not fill the GPU with warps.
const ArchTuning& cached_arch_tuning() {
    static ArchTuning table[32];
    static std::atomic<unsigned> ready{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        cudaGetLastError();
        static const ArchTuning fallback = arch_tuning_for(0, 0, false, 0.0);
        return fallback;
    }
    const unsigned bit = 1u << static_cast<unsigned>(dev);
    if (!(ready.load(std::memory_order_acquire) & bit)) {
        table[dev] = detect_arch_tuning(dev);
        ready.fetch_or(bit, std::memory_order_release);
    }
    return table[dev];
}

template <int T, int NC, bool PAIR, int MODE, int RMAX>
void launch_r(const DArgs& a, int cap, cudaStream_t s) {
    const ArchTuning& at = cached_arch_tuning();
    int r = RMAX;
    const int forced = g_rows_override.load(std::memory_order_relaxed);
    if (forced > 0) {
        r = forced < RMAX ? forced : RMAX;
    } else {
        const int arch_cap = (T == kTypeQ8_0) ? at.mmvq_rows_q8_0
                           : (T == kTypeIQ2_XXS || T == kTypeIQ2_XS || T == kTypeIQ3_XXS || T == kTypeIQ3_S ||
                              T == kTypeIQ2_S || T == kTypeIQ4_XS || T == kTypeIQ1_S || T == kTypeIQ1_M) ? at.mmvq_rows_iq
                                                                   : at.mmvq_rows_q4k;
        if (arch_cap < r) r = arch_cap;
        const int min_warps = at.mmvq_min_warps > 0 ? at.mmvq_min_warps : 1024;
        while (r > 1 && (long long) ((a.n_out + r - 1) / r) * a.items * ((a.ncols + NC - 1) / NC) < min_warps) r >>= 1;
    }
    if constexpr (RMAX >= 4) {
        if (r >= 4) return launch<T, NC, PAIR, MODE, 4>(a, cap, s);
    }
    if constexpr (RMAX >= 2) {
        if (r >= 2) return launch<T, NC, PAIR, MODE, 2>(a, cap, s);
    }
    launch<T, NC, PAIR, MODE, 1>(a, cap, s);
}

template <int T, bool PAIR, int MODE>
void launch_nc(int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    if constexpr (MODE == 0 && T == kTypeQ8_0) {
        if (nc_max <= 1 && a.ncols == 1 && a.idx == nullptr && g_rows_override.load(std::memory_order_relaxed) == 0) {
            if constexpr (!PAIR) {
                if (a.items > 1 && a.n_in == 192) {
                    const unsigned gy = static_cast<unsigned>(std::max(1, std::min(a.items, std::min(cap, kMaxGridY))));
                    const dim3 grid(static_cast<unsigned>((a.n_out + 7) / 8), gy, 1);
                    q8_k192_grouped_k<<<grid, 128, 0, s>>>(a.w0, a.ws0, a.x, a.xs, a.y0, a.n_out, a.items);
                    return;
                }
                if (a.items > 1 && a.n_in == 512) {
                    const unsigned gy = static_cast<unsigned>(std::max(1, std::min(a.items, std::min(cap, kMaxGridY))));
                    const dim3 grid(static_cast<unsigned>((a.n_out + 3) / 4), gy, 1);
                    q8_k512_grouped_k<<<grid, 64, 0, s>>>(a.w0, a.ws0, a.x, a.xs, a.y0, a.n_out, a.items);
                    return;
                }
                if (a.items == 1 && a.n_out >= 512 && a.n_in >= 512) {
                    const dim3 grid(static_cast<unsigned>((a.n_out + 3) / 4), 1, 1);
                    q8_1col_nw2_k<<<grid, 64, 0, s>>>(a.w0, a.x, a.y0, a.n_in, a.n_out);
                    return;
                }
            } else {
                if (a.items == 1 && a.n_out >= 512 && a.n_in >= 512) {
                    const dim3 grid(static_cast<unsigned>((a.n_out + 1) / 2), 1, 1);
                    q8_1col_pair_nw2_k<<<grid, 64, 0, s>>>(a.w0, a.w1, a.x, a.y0, a.y1, a.n_in, a.n_out);
                    return;
                }
            }
        }
    }
    // Q8_0 weights cost five load requests a block, so more rows a warp than 2 stops paying there; a pair carries two
    // matrices already and takes half the rows.
    constexpr int kWide = (T == kTypeQ8_0) ? 2 : 4;
    if (nc_max <= 1) launch_r<T, 1, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 2) launch_r<T, 2, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 4) launch_r<T, 4, PAIR, MODE, PAIR ? 1 : kWide>(a, cap, s);
    else launch_r<T, 8, PAIR, MODE, PAIR ? 1 : 2>(a, cap, s);
}

template <bool PAIR, int MODE>
bool launch_type(int type, int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    switch (type) {
        case kTypeQ4_0: launch_nc<kTypeQ4_0, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ4_1: launch_nc<kTypeQ4_1, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ5_0: launch_nc<kTypeQ5_0, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ5_1: launch_nc<kTypeQ5_1, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ8_0: launch_nc<kTypeQ8_0, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 10: launch_nc<10, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 11: launch_nc<11, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ4_K: launch_nc<kTypeQ4_K, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 13: launch_nc<13, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ6_K: launch_nc<kTypeQ6_K, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 16: launch_nc<16, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 17: launch_nc<17, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 18: launch_nc<18, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 19: launch_nc<19, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 20: launch_nc<20, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 21: launch_nc<21, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 22: launch_nc<22, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 23: launch_nc<23, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 29: launch_nc<29, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 39: launch_nc<39, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 40: launch_nc<40, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 41: launch_nc<41, PAIR, MODE>(nc_max, a, cap, s); return true;
        case 42: launch_nc<42, PAIR, MODE>(nc_max, a, cap, s); return true;
        default: return false;
    }
}

int block_elems(int type) {
    return (type == kTypeQ4_0 || type == kTypeQ4_1 || type == kTypeQ5_0 || type == kTypeQ5_1 ||
            type == kTypeQ8_0 || type == 20 || type == 39) ? 32 :
           (type == 40 || type == 42) ? 64 : (type == 41 ? 128 : 256);
}
int block_bytes(int type) {
    switch (type) {
        case kTypeQ4_0: return 18;
        case kTypeQ4_1: return 20;
        case kTypeQ5_0: return 22;
        case kTypeQ5_1: return 24;
        case kTypeQ8_0: return 34;
        case 10:        return 84;   // Q2_K
        case 11:        return 110;  // Q3_K
        case kTypeQ4_K: return 144;
        case 13:        return 176;  // Q5_K
        case kTypeQ6_K: return 210;
        case 16:        return 66;   // IQ2_XXS
        case 17:        return 74;   // IQ2_XS
        case 18:        return 98;   // IQ3_XXS
        case 19:        return 50;   // IQ1_S
        case 20:        return 18;   // IQ4_NL
        case 21:        return 110;  // IQ3_S
        case 22:        return 82;   // IQ2_S
        case 23:        return 136;  // IQ4_XS
        case 29:        return 56;   // IQ1_M
        case 39:        return 17;   // MXFP4
        case 40:        return 36;   // NVFP4
        case 41:        return 18;   // Q1_0
        case 42:        return 18;   // Q2_0
        default:        return 210;
    }
}

void check_shape(const char* who, int type, int n_in, int n_out, int ncols, const void* s) {
    if (s == nullptr) throw std::invalid_argument(std::string(who) + ": a stream is required");
    if (n_in <= 0 || n_out <= 0 || ncols < 1 || n_in % block_elems(type) != 0)
        throw std::invalid_argument(std::string(who) + ": bad shape (n_in " + std::to_string(n_in) + " n_out " +
                                    std::to_string(n_out) + " ncols " + std::to_string(ncols) + ") for type " +
                                    std::to_string(type));
}

template <int MODE>
bool run_gu_swiglu(const char* who, int type, const void* wg, size_t wsg, const void* wu, size_t wsu,
                   const void* x, size_t xs, void* y_q8, int n_in, int n_out, int n_group, int ncols,
                   float clamp, const int32_t* idx, int nc_max, int cap, void* stream) {
    if (!mmvq_supported(type) || n_out <= 0 || n_out % 32 != 0 || y_q8 == nullptr) return false;
    check_shape(who, type, n_in, n_out, ncols, stream);
    if (MODE == 1 && idx == nullptr) return false;
    if (n_group < 1) return true;
    GuSwigluArgs a{};
    a.wg = static_cast<const char*>(wg);
    a.wsg = wsg;
    a.wu = static_cast<const char*>(wu);
    a.wsu = wsu;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y_q8 = static_cast<char*>(y_q8);
    a.out_rowb = act_row_size(n_out);
    a.out_dsz = row_dsz(n_out);
    a.clamp = clamp;
    a.n_in = n_in;
    a.n_out = n_out;
    a.ncols = ncols;
    a.n_group = n_group;
    a.items = n_group;
    return launch_gu_swiglu_type<MODE>(type, nc_max, a, cap, static_cast<cudaStream_t>(stream));
}

int nc_for(int nc_max) { return nc_max <= 1 ? 1 : nc_max <= 2 ? 2 : nc_max <= 4 ? 4 : 8; }

/// One matrix per group (stride ws), `ncols` columns, optionally paired, mode 0.
bool run_grouped(const char* who, int type, const void* w1, size_t ws1, const void* w2, size_t ws2, const void* x,
                 size_t xs, float* y1, float* y2, int n_in, int n_out, int n_group, int ncols, void* stream,
                 const int32_t* idx, int grid_cap, bool throw_unsupported) {
    if (!mmvq_supported(type)) {
        if (throw_unsupported) throw std::invalid_argument(std::string(who) + ": unsupported weight type " + std::to_string(type));
        return false;
    }
    check_shape(who, type, n_in, n_out, ncols, stream);
    if (n_group < 1) return true;
    const int nc_max = std::min(ncols, 8);
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y0 = y1;
    a.y1 = y2;
    a.n_in = n_in;
    a.n_out = n_out;
    a.ncols = ncols;
    a.n_group = n_group;
    a.items = n_group;
    const auto s = static_cast<cudaStream_t>(stream);
    return w2 != nullptr ? launch_type<true, 0>(type, nc_max, a, grid_cap, s) : launch_type<false, 0>(type, nc_max, a, grid_cap, s);
}

bool run_window(const char* who, int type, const void* w1, size_t ws1, const void* w2, size_t ws2, const void* x,
                size_t xs, float* y1, float* y2, int n_in, int n_out, int n_group, void* stream, const int32_t* idx, int tokens) {
    if (!mmvq_supported(type)) return false;
    check_shape(who, type, n_in, n_out, 1, stream);
    if (idx == nullptr) throw std::invalid_argument(std::string(who) + ": the window needs its index array");
    if (n_group < 1) return true;
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y0 = y1;
    a.y1 = y2;
    a.n_in = n_in;
    a.n_out = n_out;
    a.ncols = 1;
    a.n_group = n_group;
    a.items = n_group;
    const auto s = static_cast<cudaStream_t>(stream);
    // the longest run of one expert is the number of tokens of the window: that many columns a leader (0: entries / 16)
    const int nc_max = std::min(8, std::max(1, tokens > 0 ? tokens : (n_group + 15) / 16));
    return w2 != nullptr ? launch_type<true, 1>(type, nc_max, a, kMaxGridY, s) : launch_type<false, 1>(type, nc_max, a, kMaxGridY, s);
}

}  // namespace

void mmvq_set_rows_per_warp(int r) { g_rows_override.store(r, std::memory_order_relaxed); }

bool mmvq_supported(int type) noexcept {
    return type == kTypeQ4_0 || type == kTypeQ4_1 || type == kTypeQ5_0 || type == kTypeQ5_1 ||
           type == kTypeQ8_0 || type == 10 || type == 11 || type == kTypeQ4_K || type == 13 || type == kTypeQ6_K ||
           type == 16 || type == 17 || type == 18 || type == 19 || type == 20 || type == 21 || type == 22 ||
           type == 23 || type == 29 || type == 39 || type == 40 || type == 41 || type == 42;
}

std::size_t mmvq_weight_bytes(int type, int n_in, int n_out) {
    switch (type) {
        case kTypeF32: return (std::size_t) n_in * n_out * 4;
        case kTypeF16:
        case kTypeBF16: return (std::size_t) n_in * n_out * 2;
        case kTypeQ4_0:
        case kTypeQ4_1:
        case kTypeQ5_0:
        case kTypeQ5_1:
        case kTypeQ8_0:
        case 10:  // Q2_K
        case 11:  // Q3_K
        case kTypeQ4_K:
        case 13:  // Q5_K
        case kTypeQ6_K:
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 19:  // IQ1_S
        case 20:  // IQ4_NL
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
        case 29:  // IQ1_M
        case 39:  // MXFP4
        case 40:  // NVFP4
        case 41:  // Q1_0
        case 42:  // Q2_0
            if (n_in % block_elems(type) != 0) throw std::invalid_argument("mmvq_weight_bytes: n_in is not a whole number of blocks");
            return (std::size_t) (n_in / block_elems(type)) * block_bytes(type) * (std::size_t) n_out;
        default: throw std::invalid_argument("mmvq_weight_bytes: unsupported weight type " + std::to_string(type));
    }
}

void prepare_decode_mv_device() {}

void mmvq(int type, const void* weights, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    run_grouped("mmvq", type, weights, 0, nullptr, 0, x, 0, y, nullptr, n_in, n_out, 1, ncols, stream, nullptr,
                kMaxGridY, true);
}

bool mmvq_dual_q8(const void* w0, const void* w1, const void* x, float* y0, float* y1,
                  int n_in, int n_out0, int n_out1, void* stream) {
    if (!w0 || !w1 || !x || !y0 || !y1 || !stream) return false;
    if (n_in < 512 || (n_in & 31) != 0 || n_out0 <= 0 || n_out1 <= 0 || (n_out0 & 1) != 0) return false;
    const int n_tot = n_out0 + n_out1;
    const dim3 grid(static_cast<unsigned>((n_tot + 3) / 4), 1, 1);
    q8_1col_dual_nw2_k<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const char*>(w0), static_cast<const char*>(w1), static_cast<const char*>(x),
        y0, y1, n_in, n_out0, n_out1);
    return true;
}

bool mmvq_pair(int type, const void* w1, const void* w2, const void* x, float* y1, float* y2, int n_in, int n_out,
               int ncols, void* stream) {
    return run_grouped("mmvq_pair", type, w1, 0, w2, 0, x, 0, y1, y2, n_in, n_out, 1, ncols, stream, nullptr,
                       kMaxGridY, false);
}

bool mmvq_grouped_supported(int type, int ncols) { return mmvq_supported(type) && ncols == 1; }

void mmvq_grouped_context(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                          std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, void* stream,
                          const int32_t* w_index, int) {
    run_grouped("mmvq_grouped", type, weights, w_stride_bytes, nullptr, 0, x, x_stride_bytes, y, nullptr, n_in, n_out,
                n_group, 1, stream, w_index, kMaxGridY, true);
}

void mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes, const void* x, std::size_t x_stride_bytes,
                  float* y, int n_in, int n_out, int n_group, void* stream, const int32_t* w_index) {
    mmvq_grouped_context(type, weights, w_stride_bytes, x, x_stride_bytes, y, n_in, n_out, n_group, stream, w_index, 1);
}

bool mmvq_grouped_pair(int type, const void* w1, std::size_t w1_stride_bytes, const void* w2,
                       std::size_t w2_stride_bytes, const void* x, std::size_t x_stride_bytes, float* y1, float* y2,
                       int n_in, int n_out, int n_group, void* stream, const int32_t* w_index, int) {
    return run_grouped("mmvq_grouped_pair", type, w1, w1_stride_bytes, w2, w2_stride_bytes, x, x_stride_bytes, y1, y2,
                       n_in, n_out, n_group, 1, stream, w_index, kMaxGridY, false);
}

bool mmvq_grouped_multi(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                        std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, int ncols, void* stream,
                        const int32_t* w_index) {
    if (ncols < 1 || ncols > 16) return false;
    return run_grouped("mmvq_grouped_multi", type, weights, w_stride_bytes, nullptr, 0, x, x_stride_bytes, y, nullptr,
                       n_in, n_out, n_group, ncols, stream, w_index, kMaxGridY, false);
}

bool mmvq_grouped_compact_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                               const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int ng,
                               void* stream, const int32_t* ids, int) {
    return mmvq_grouped_pair(type, gate, gs, up, us, x, xs, yg, yu, ni, no, ng, stream, ids, 1);
}

void mmvq_grouped_compact_miss(int type, const void* weights, std::size_t ws, const void* x, std::size_t xs, float* y,
                               int ni, int no, int ng, void* stream, const int32_t* ids, int) {
    mmvq_grouped_context(type, weights, ws, x, xs, y, ni, no, ng, stream, ids, 1);
}

bool mmvq_window(int type, const void* weights, std::size_t w_stride, const void* x, std::size_t x_stride, float* y,
                 int n_in, int n_out, int n_group, void* stream, const int32_t* sorted_ids, const void* weights2,
                 std::size_t w_stride2, float* y2) {
    if ((weights2 == nullptr) != (y2 == nullptr)) return false;
    return run_window("mmvq_window", type, weights, w_stride, weights2, w_stride2, x, x_stride, y, y2, n_in, n_out,
                      n_group, stream, sorted_ids, 0);
}

bool mmvq_window_pair(int type, const void* gate, std::size_t gate_stride, const void* up, std::size_t up_stride,
                      const void* x, std::size_t x_stride, float* ygate, float* yup, int ni, int no, int entries,
                      const int32_t* indices, int tokens, void* stream) {
    return run_window("mmvq_window_pair", type, gate, gate_stride, up, up_stride, x, x_stride, ygate, yup, ni, no,
                      entries, stream, indices, tokens);
}

bool mmvq_window_striped_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                              const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int entries,
                              void* stream, const int32_t* ids, int stripes) {
    return run_grouped("mmvq_window_striped_pair", type, gate, gs, up, us, x, xs, yg, yu, ni, no, entries, 1, stream, ids,
                       std::max(1, stripes), false);
}

bool mmvq_window_striped(int type, const void* w, std::size_t ws, const void* x, std::size_t xs, float* y, int ni,
                         int no, int entries, void* stream, const int32_t* ids, int stripes) {
    return run_grouped("mmvq_window_striped", type, w, ws, nullptr, 0, x, xs, y, nullptr, ni, no, entries, 1, stream, ids,
                       std::max(1, stripes), false);
}

bool fused_gu_swiglu_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_GU_SWIGLU");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool mmvq_pair_swiglu_quant(int type, const void* w_gate, const void* w_up, const void* x, void* y_q8,
                            int n_in, int n_out, int ncols, float clamp, void* stream) {
    return run_gu_swiglu<0>("mmvq_pair_swiglu_quant", type, w_gate, 0, w_up, 0, x, 0, y_q8, n_in, n_out, 1, ncols,
                            clamp, nullptr, std::min(ncols, 8), kMaxGridY, stream);
}

bool mmvq_grouped_pair_swiglu_quant(int type, const void* w_gate, std::size_t gate_stride,
                                    const void* w_up, std::size_t up_stride,
                                    const void* x, std::size_t x_stride, void* y_q8,
                                    int n_in, int n_out, int n_group, float clamp,
                                    const int32_t* w_index, void* stream, int grid_cap) {
    return run_gu_swiglu<0>("mmvq_grouped_pair_swiglu_quant", type, w_gate, gate_stride, w_up, up_stride, x, x_stride,
                            y_q8, n_in, n_out, n_group, 1, clamp, w_index, 1, std::max(1, grid_cap), stream);
}

bool mmvq_window_pair_swiglu_quant(int type, const void* w_gate, std::size_t gate_stride,
                                   const void* w_up, std::size_t up_stride,
                                   const void* x, std::size_t x_stride, void* y_q8,
                                   int n_in, int n_out, int entries, float clamp,
                                   const int32_t* indices, int tokens, void* stream) {
    const int nc_max = std::min(8, std::max(1, tokens > 0 ? tokens : (entries + 15) / 16));
    return run_gu_swiglu<1>("mmvq_window_pair_swiglu_quant", type, w_gate, gate_stride, w_up, up_stride, x, x_stride,
                            y_q8, n_in, n_out, entries, 1, clamp, indices, nc_max, kMaxGridY, stream);
}

}  // namespace strata::hy4_flash::own
