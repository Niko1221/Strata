// src/ling32/sycl/ling32_sy_k_moe_xmx.cpp - the grouped-by-expert routed-expert GEMMs (moe_tc_gu / moe_tc_dn) on the XMX engines of Intel GPUs (joint_matrix, fp16 operands, fp32 accumulation).
//
// Same arithmetic idea as the CUDA kernels of ling32_moe_tc.cu (exact weights, hi + lo activations, group scale on the fp32 sums):
//   * a tile is up to 16 (token, expert) pairs of ONE expert against 128 weight rows per work-group; the work-group walks the K dimension superblock by superblock;
//   * the weights of each 64-group of a superblock are decoded (16-bit loads) to fp16 integers (q - kHalf for S2..S6, int8
//     for S8: exact) in the VNNI-2 packed layout of the B operand (exact);
//   * the activations of the group are scaled per pair by a power of two that brings the group maximum to [2^10, 2^11), split into fp16 hi + lo (so x = (hi + lo) * 2^-e to ~22 bits) and stored row-major as the A operand;
//   * per group a fresh fp32 accumulator gets  sum_k q[row][k] * (hi + lo)[pair][k]  from 2 x 4 DPAS steps (K = 16 each) and is merged into the fp32 running total with the factor eff[row] * 2^-e[pair].
// Shapes: Battlemage (and PVC / Lunar Lake / Panther Lake) run joint_matrix with 16-wide sub-groups, A 8x16, B 16x16, C 8x16; Alchemist (acm_g10 / g11 / g12) with 8-wide sub-groups, B 16x8, C 8x8.
// The joint_matrix code exists only in the device passes of those targets (the __SYCL_TARGET_INTEL_GPU_*__ macros, like the owner's ink_sy_intelarc_xmx.h); in every other pass (spir64 JIT) the same
// kernel runs a plain fp32 loop over the same shared-memory tiles, so results do not depend on the device, only the speed does.  moe_xmx_try() tells the caller whether it ran.
// Never an 8-wide sub-group in a pass for a Battlemage target (IGC ICE on bmg_g31): the 8-wide kernel declares 16 there and is never launched on such a device.
//
// Layout assumption of the merge: a work-item of an 8 x N accumulator holds one column (N index = its lane) and the 8 rows as its elements (element i = row i); here rows are the pairs and the
// columns the weight rows, so lane = weight row and element i = pair (i, or 8 + i for the second accumulator).  ling32_moe_sy_test checks it against the per-pair kernels.
#include "ling32_sy.hpp"

#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define L32_HAVE_JM 1
#else
#define L32_HAVE_JM 0
#endif

#if L32_HAVE_JM && defined(__SYCL_DEVICE_ONLY__)
#if (defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__) && __SYCL_TARGET_INTEL_GPU_LNL_M__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_PTL_H__) && __SYCL_TARGET_INTEL_GPU_PTL_H__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_U__) && __SYCL_TARGET_INTEL_GPU_PTL_U__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_PVC__) && __SYCL_TARGET_INTEL_GPU_PVC__ == 1)
#define L32_PASS_JM16 1
#endif
#if (defined(__SYCL_TARGET_INTEL_GPU_ACM_G10__) && __SYCL_TARGET_INTEL_GPU_ACM_G10__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_ACM_G11__) && __SYCL_TARGET_INTEL_GPU_ACM_G11__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_ACM_G12__) && __SYCL_TARGET_INTEL_GPU_ACM_G12__ == 1)
#define L32_PASS_JM8 1
#endif
#endif
#ifndef L32_PASS_JM16
#define L32_PASS_JM16 0
#endif
#ifndef L32_PASS_JM8
#define L32_PASS_JM8 0
#endif
// the sub-group size of the 8-wide kernel: 8 everywhere except in a pass for a 16-wide target (where the kernel is dead code and must not ask for 8)
#if L32_PASS_JM16
#define L32_SG8_SIZE 16
#else
#define L32_SG8_SIZE 8
#endif

namespace strata::ling32::gpu {
namespace {

constexpr int kTnMax = 32;   // pairs per tile, at most (the tile list of moe_tc_route: 16 or 32, see xmx_plan)
constexpr int kBmr = 128;    // weight rows per work-group
constexpr int kWg = 128;     // work-group size
constexpr int kLdb = kBmr * 2 + 8;   // halves between VNNI rows of the B tile (a multiple of 8, not of 32 banks)
constexpr int kXld = 72;     // halves per activation row of the A tiles

// shared memory of one work-group, carved from one char array
struct Smem {
    uint16_t* sB;     // [32][kLdb] halves: VNNI-2 packed weights of the group, element (k, row) at (k >> 1) * kLdb + row * 2 + (k & 1)
    uint16_t* sXh;    // [32][kXld] halves
    uint16_t* sXl;    // [32][kXld]
    float* sC;        // [nsg][TN][JN] floats, aliases sB (used after the last group)
    float* sIsc;      // [32]
    float* sEff;      // [kBmr]
    int* sPairs;      // [32]
    static constexpr size_t bytes(int tn) {
        return size_t(32) * kLdb * 2 + size_t(2) * tn * kXld * 2 + kTnMax * 4 + kBmr * 4 + kTnMax * 4 + 64;
    }
    explicit Smem(char* p, int tn) {
        sB = reinterpret_cast<uint16_t*>(p); p += size_t(32) * kLdb * 2;
        sXh = reinterpret_cast<uint16_t*>(p); p += size_t(tn) * kXld * 2;
        sXl = reinterpret_cast<uint16_t*>(p); p += size_t(tn) * kXld * 2;
        sC = reinterpret_cast<float*>(sB);   // the result tiles reuse the weight tile after the last group
        sIsc = reinterpret_cast<float*>(p); p += kTnMax * 4;
        sEff = reinterpret_cast<float*>(p); p += kBmr * 4;
        sPairs = reinterpret_cast<int*>(p);
    }
};

// 8 weights idx0 .. idx0 + 7 (idx0 % 8 == 0) of a superblock payload (pl even-aligned: 16-bit loads from global memory, the rows stay in cache) as 4 packed fp16 pairs holding q - kHalf (S2..S6) or the
// int8 q (S8), exact in fp16.  Two weights per step in the two 16-bit lanes of a word: the integer field is placed in the mantissa of a half that has a fixed exponent (512 + q for the half-integer codes: the
// mantissa step is 0.5 there, so the field 2q gives 512 + q; 1024 + 128 + q for S8: the field q ^ 0x80 = q + 128) and one packed half subtraction of the constant (512 + kHalf, 1152) leaves the weight.
// the 16-bit words of the payload that the 8 weights idx0 .. idx0 + 7 need (pl even-aligned, 16-bit global loads): S8 4 words of q, S2 the word of 2-bit fields, S3 that + the word holding the
// high-bit byte, S4 two words of nibbles, S5 / S6 two words of nibbles + the word with the high bits.  All the loads of a thread are issued before any of them is used.
template <int CODE>
inline void load_raw(const uint8_t* pl, int idx0, uint32_t r[4]) {
    auto rd16 = [&](int off) -> uint32_t { return *reinterpret_cast<const uint16_t*>(pl + off); };
    r[0] = r[1] = r[2] = r[3] = 0;
    if (CODE == 8) {
        for (int i = 0; i < 4; ++i) r[i] = rd16(idx0 + 2 * i);
    } else if (CODE == 2 || CODE == 3) {
        r[0] = rd16(idx0 >> 2);
        if (CODE == 3) r[1] = rd16((64 + (idx0 >> 3)) & ~1);
    } else {
        r[0] = rd16(idx0 >> 1);
        r[1] = rd16((idx0 >> 1) + 2);
        if (CODE == 5) r[2] = rd16((128 + (idx0 >> 3)) & ~1);
        else if (CODE == 6) r[2] = rd16(128 + (idx0 >> 2));
    }
}

template <int CODE>
inline void decode_raw(const uint32_t r[4], int idx0, uint32_t out[4]) {
    using h2 = sycl::vec<sycl::half, 2>;
    constexpr float kBase = CODE == 8 ? 1152.0f : 512.0f + sy::Sk<CODE>::kHalf;
    const h2 cst(static_cast<sycl::half>(kBase), static_cast<sycl::half>(kBase));
    auto fin = [&](uint32_t w) -> uint32_t {   // w: two integer fields (lo lane, hi lane at bit 16)
        const uint32_t u = CODE == 8 ? ((w ^ 0x00800080u) | 0x64006400u) : ((w << 1) | 0x60006000u);
        const h2 r = sycl::bit_cast<h2>(u) - cst;
        return sycl::bit_cast<uint32_t>(r);
    };
    if (CODE == 8) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = r[i];
            out[i] = fin((v & 0xFFu) | ((v & 0xFF00u) << 8));
        }
    } else if (CODE == 2 || CODE == 3) {
        const uint32_t v = r[0];
        const uint32_t hb = CODE == 3 ? ((r[1] >> (8 * ((idx0 >> 3) & 1))) & 0xFFu) : 0u;
        for (int i = 0; i < 4; ++i) {
            const uint32_t t = v >> (4 * i);
            uint32_t w = (t & 3u) | ((t & 0xCu) << 14);
            if (CODE == 3) {
                const uint32_t t2 = hb >> (2 * i);
                w |= ((t2 & 1u) << 2) | ((t2 & 2u) << 17);
            }
            out[i] = fin(w);
        }
    } else {
        const uint32_t va = r[0], vb = r[1];
        const uint32_t hb = CODE == 5 ? ((r[2] >> (8 * ((idx0 >> 3) & 1))) & 0xFFu) : 0u;
        const uint32_t hh = CODE == 6 ? r[2] : 0u;
        for (int i = 0; i < 4; ++i) {
            const uint32_t t = (i < 2 ? va : vb) >> (8 * (i & 1));
            uint32_t w = (t & 0xFu) | ((t & 0xF0u) << 12);
            if (CODE == 5) {
                const uint32_t t2 = hb >> (2 * i);
                w |= ((t2 & 1u) << 4) | ((t2 & 2u) << 19);
            } else if (CODE == 6) {
                const uint32_t t2 = hh >> (4 * i);
                w |= ((t2 & 3u) << 4) | ((t2 & 0xCu) << 18);
            }
            out[i] = fin(w);
        }
    }
}

inline uint32_t pack2(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

// phase A of one 64-group: weights of the 128 rows into sB, per-row scale into sEff, the activations of the TN pairs split into sXh / sXl and the pair scales into sIsc.
// One thread per weight row (kWg == kBmr): the 8 chunks of 8 weights of its 64-group are decoded CB at a time (all loads of a batch first), and consecutive threads store consecutive words of a
// VNNI row of sB, so the shared-memory stores do not conflict (with 8 threads per row, 4 of a sub-group hit the same banks).
template <int CODE, bool DN, int TN, int CB>
inline void phase_a(const sy::Blk& b, Smem& sm, const uint8_t* wbase, int rows, int nsb, int row0, int sb, int g, int dbg, const float* x, int K, int nt, int top_k) {
    static_assert(kWg == kBmr, "one thread per weight row");
    constexpr int SBB = sy::Sk<CODE>::kBytes;
    const int tid = b.tid();
    const int r = tid;
    const int grow = row0 + r < rows ? row0 + r : row0;
    const uint8_t* rowg = wbase + (static_cast<size_t>(grow) * nsb + sb) * SBB;
    if (!(dbg & 1)) {
        uint32_t* sB32 = reinterpret_cast<uint32_t*>(sm.sB);
#pragma unroll
        for (int c0 = 0; c0 < 8; c0 += CB) {
            uint32_t raw[CB][4];
#pragma unroll
            for (int c = 0; c < CB; ++c) load_raw<CODE>(rowg + 6, g * 64 + (c0 + c) * 8, raw[c]);
#pragma unroll
            for (int c = 0; c < CB; ++c) {
                uint32_t wq[4];
                decode_raw<CODE>(raw[c], g * 64 + (c0 + c) * 8, wq);
#pragma unroll
                for (int j = 0; j < 4; ++j) sB32[((c0 + c) * 4 + j) * (kLdb / 2) + r] = wq[j];
            }
        }
    }
    {
        const float Dh = sy::h2f(static_cast<uint16_t>(*reinterpret_cast<const uint16_t*>(rowg)));
        sm.sEff[r] = (row0 + r < rows) ? Dh * (static_cast<float>(rowg[2 + g]) / 255.0f) : 0.0f;
    }
    if (!(dbg & 2)) {
        const int kk8 = (tid & 7) * 8;
        for (int qq = 0; qq < TN / 16; ++qq) {   // 16 pairs per pass of the 128 threads: 8 threads (8 values each) per pair
            const int pr = (tid >> 3) + 16 * qq;
            const bool x_ok = pr < nt;
            const size_t xrow = static_cast<size_t>(DN ? sm.sPairs[pr] : sm.sPairs[pr] / top_k);
            float v[8];
            const float* xp = x + xrow * K + (sb * 4 + g) * 64 + kk8;
            float am = 0.0f;
            for (int i = 0; i < 8; ++i) {
                v[i] = x_ok ? xp[i] : 0.0f;
                am = sycl::fmax(am, sycl::fabs(v[i]));
            }
            for (int m = 4; m >= 1; m >>= 1) am = sycl::fmax(am, b.shfl_xor(am, m));
            int e = static_cast<int>((sycl::bit_cast<uint32_t>(am) >> 23) & 255u) - 127;
            e = sycl::max(e, -100);
            const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + 10 - e) << 23);
            const float isc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + e - 10) << 23);
            if ((tid & 7) == 0) sm.sIsc[pr] = isc;
            uint16_t hi[8], lo[8];
            for (int i = 0; i < 8; ++i) {
                const float s = v[i] * sc;
                hi[i] = sy::f2h(s);
                lo[i] = sy::f2h(s - sy::h2f(hi[i]));
            }
            uint32_t* xh32 = reinterpret_cast<uint32_t*>(sm.sXh) + (pr * kXld + kk8) / 2;
            uint32_t* xl32 = reinterpret_cast<uint32_t*>(sm.sXl) + (pr * kXld + kk8) / 2;
            for (int i = 0; i < 4; ++i) {
                xh32[i] = pack2(hi[2 * i], hi[2 * i + 1]);
                xl32[i] = pack2(lo[2 * i], lo[2 * i + 1]);
            }
        }
    }
}

// the body of one tile (TN = 16 or 32 pairs) for one weight code
template <int CODE, bool DN, int JN, int TN, int CB>
inline void tile_body(const sy::Blk& b, Smem& sm, const uint8_t* wbase, int rows, int K, const float* x, float* out, const int* pairs, int nt, int top_k, int row0, int dbg, int ostride, bool accum, int tok0) {
    constexpr bool kJm = (JN == 16 && L32_PASS_JM16) || (JN == 8 && L32_PASS_JM8);
    const int tid = b.tid(), nsb = K >> 8;
    const int sgi = tid / JN, lane = tid % JN;
    if (tid < TN) sm.sPairs[tid] = tid < nt ? (pairs ? pairs[tid] : tok0 + tid) : 0;   // pairs == nullptr: the trunk GEMM, token tok0 + m
    b.sync();
    const int rbase = sgi * JN;
    float* sCs = sm.sC + sgi * TN * JN;
    if constexpr (kJm) {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        auto sg = b.it.get_sub_group();
        auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sB));
        auto pH = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sXh));
        auto pL = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sXl));
        auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCs);
        // joint_matrix variables stay flat in one scope per variant (IGC), 8 pairs (one M = 8 tile) each
        if constexpr (TN == 16) {
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, JN> t0, t1, c0, c1;
            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, JN, jm::layout::ext_intel_packed> bm;
            jm::joint_matrix_fill(sg, t0, 0.0f);
            jm::joint_matrix_fill(sg, t1, 0.0f);
            for (int sb = 0; sb < nsb; ++sb) {
                for (int g = 0; g < 4; ++g) {
                    phase_a<CODE, DN, TN, CB>(b, sm, wbase, rows, nsb, row0, sb, g, dbg, x, K, nt, top_k);
                    b.sync();
                    jm::joint_matrix_fill(sg, c0, 0.0f);
                    jm::joint_matrix_fill(sg, c1, 0.0f);
                    if (!(dbg & 4)) {
                        for (int ks = 0; ks < 4; ++ks) {
                            jm::joint_matrix_load(sg, bm, pB + ks * 8 * kLdb + rbase * 2, kLdb);
                            jm::joint_matrix_load(sg, a0, pH + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a1, pH + 8 * kXld + ks * 16, kXld);
                            jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                            jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                            jm::joint_matrix_load(sg, a0, pL + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a1, pL + 8 * kXld + ks * 16, kXld);
                            jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                            jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                        }
                    }
                    const float eff = sm.sEff[rbase + lane];
                    int ia = 0;
                    jm::joint_matrix_apply(sg, t0, c0, [&](float& t, float& c) { t += (eff * sm.sIsc[ia]) * c; ++ia; });
                    ia = 8;
                    jm::joint_matrix_apply(sg, t1, c1, [&](float& t, float& c) { t += (eff * sm.sIsc[ia]) * c; ++ia; });
                    b.sync();
                }
            }
            jm::joint_matrix_store(sg, t0, pC, JN, jm::layout::row_major);
            jm::joint_matrix_store(sg, t1, pC + 8 * JN, JN, jm::layout::row_major);
        } else {
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, JN> t0, t1, t2, t3, c0, c1, c2, c3;
            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1, a2, a3;
            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, JN, jm::layout::ext_intel_packed> bm;
            jm::joint_matrix_fill(sg, t0, 0.0f);
            jm::joint_matrix_fill(sg, t1, 0.0f);
            jm::joint_matrix_fill(sg, t2, 0.0f);
            jm::joint_matrix_fill(sg, t3, 0.0f);
            for (int sb = 0; sb < nsb; ++sb) {
                for (int g = 0; g < 4; ++g) {
                    phase_a<CODE, DN, TN, CB>(b, sm, wbase, rows, nsb, row0, sb, g, dbg, x, K, nt, top_k);
                    b.sync();
                    jm::joint_matrix_fill(sg, c0, 0.0f);
                    jm::joint_matrix_fill(sg, c1, 0.0f);
                    jm::joint_matrix_fill(sg, c2, 0.0f);
                    jm::joint_matrix_fill(sg, c3, 0.0f);
                    if (!(dbg & 4)) {
                        for (int ks = 0; ks < 4; ++ks) {
                            jm::joint_matrix_load(sg, bm, pB + ks * 8 * kLdb + rbase * 2, kLdb);
                            jm::joint_matrix_load(sg, a0, pH + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a1, pH + 8 * kXld + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a2, pH + 16 * kXld + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a3, pH + 24 * kXld + ks * 16, kXld);
                            jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                            jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                            jm::joint_matrix_mad(sg, c2, a2, bm, c2);
                            jm::joint_matrix_mad(sg, c3, a3, bm, c3);
                            jm::joint_matrix_load(sg, a0, pL + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a1, pL + 8 * kXld + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a2, pL + 16 * kXld + ks * 16, kXld);
                            jm::joint_matrix_load(sg, a3, pL + 24 * kXld + ks * 16, kXld);
                            jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                            jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                            jm::joint_matrix_mad(sg, c2, a2, bm, c2);
                            jm::joint_matrix_mad(sg, c3, a3, bm, c3);
                        }
                    }
                    const float eff = sm.sEff[rbase + lane];
                    int ia = 0;
                    jm::joint_matrix_apply(sg, t0, c0, [&](float& t, float& c) { t += (eff * sm.sIsc[ia]) * c; ++ia; });
                    ia = 8;
                    jm::joint_matrix_apply(sg, t1, c1, [&](float& t, float& c) { t += (eff * sm.sIsc[ia]) * c; ++ia; });
                    ia = 16;
                    jm::joint_matrix_apply(sg, t2, c2, [&](float& t, float& c) { t += (eff * sm.sIsc[ia]) * c; ++ia; });
                    ia = 24;
                    jm::joint_matrix_apply(sg, t3, c3, [&](float& t, float& c) { t += (eff * sm.sIsc[ia]) * c; ++ia; });
                    b.sync();
                }
            }
            jm::joint_matrix_store(sg, t0, pC, JN, jm::layout::row_major);
            jm::joint_matrix_store(sg, t1, pC + 8 * JN, JN, jm::layout::row_major);
            jm::joint_matrix_store(sg, t2, pC + 16 * JN, JN, jm::layout::row_major);
            jm::joint_matrix_store(sg, t3, pC + 24 * JN, JN, jm::layout::row_major);
        }
        sycl::group_barrier(sg);
        const int row = row0 + rbase + lane;
        if (row < rows)
            for (int m = 0; m < TN; ++m)
                if (m < nt) { float* o = out + static_cast<size_t>(sm.sPairs[m]) * ostride + row; *o = accum ? *o + sCs[m * JN + lane] : sCs[m * JN + lane]; }
    } else {
        float tot[TN];
        for (int m = 0; m < TN; ++m) tot[m] = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            for (int g = 0; g < 4; ++g) {
                phase_a<CODE, DN, TN, CB>(b, sm, wbase, rows, nsb, row0, sb, g, dbg, x, K, nt, top_k);
                b.sync();
                float cg[TN];
                for (int m = 0; m < TN; ++m) cg[m] = 0.0f;
                for (int k = 0; k < 64; ++k) {
                    const float w = sy::h2f(sm.sB[(k >> 1) * kLdb + (rbase + lane) * 2 + (k & 1)]);
                    for (int m = 0; m < TN; ++m) cg[m] += w * sy::h2f(sm.sXh[m * kXld + k]) + w * sy::h2f(sm.sXl[m * kXld + k]);
                }
                const float eff = sm.sEff[rbase + lane];
                for (int m = 0; m < TN; ++m) tot[m] += (eff * sm.sIsc[m]) * cg[m];
                b.sync();
            }
        }
        const int row = row0 + rbase + lane;
        if (row < rows)
            for (int m = 0; m < TN; ++m)
                if (m < nt) { float* o = out + static_cast<size_t>(sm.sPairs[m]) * ostride + row; *o = accum ? *o + tot[m] : tot[m]; }
    }
    (void)sCs;
}

template <bool DN, int JN, int TN, int CB>
void launch_xmx(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out,
                cudaStream_t s) {
    const int gx = (rows + kBmr - 1) / kBmr;
    const int ntile_bound = std::min(w.max_tiles, (P + TN - 1) / TN + std::min(w.n_exp, P));
    const int* perm = w.perm;
    const int *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *tile_e = w.tile_e, *tile_j = w.tile_j, *ntiles = w.ntiles;
    auto& q = strata::sy::queue_of(s);
    const size_t smem = Smem::bytes(TN);
    static const int dbg_env = std::getenv("L32MOE_XDBG") ? std::atoi(std::getenv("L32MOE_XDBG")) : 0;   // timing experiments: 1 no weight decode, 2 no activation split, 4 no DPAS
    const int dbg = dbg_env;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem), h);
        auto body = [=](sycl::nd_item<1> it) {
            const sy::Blk b{it};
            const int bx = b.bid() % gx, t = b.bid() / gx;
            if (t >= ntiles[0]) return;
            const int e = tile_e[t], j = tile_j[t];
            const ExpertDesc d = desc[layer_base + e];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
            if (!slab) return;
            const int first = exp_start[e] + j * TN, nt = sycl::min(TN, exp_cnt[e] - j * TN);
            const int code = DN ? d.dn_code : d.gu_code;
            const uint8_t* wbase = slab + (DN ? d.dn_off : rows);
            Smem sm(lm.get_multi_ptr<sycl::access::decorated::no>().get(), TN);
            const int row0 = bx * kBmr;
            switch (code) {
            case 2: tile_body<2, DN, JN, TN, CB>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg, rows, false, 0); break;
            case 3: tile_body<3, DN, JN, TN, CB>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg, rows, false, 0); break;
            case 4: tile_body<4, DN, JN, TN, CB>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg, rows, false, 0); break;
            case 5: tile_body<5, DN, JN, TN, CB>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg, rows, false, 0); break;
            case 6: tile_body<6, DN, JN, TN, CB>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg, rows, false, 0); break;
            default: tile_body<8, DN, JN, TN, 8>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg, rows, false, 0); break;
            }
        };
        if constexpr (JN == 16) {
            static const bool grf256 = !std::getenv("STRATA_L32_MOE_GRF") || std::atoi(std::getenv("STRATA_L32_MOE_GRF")) != 0;   // per-kernel large register file (256 GRFs): B70 S5 16 pairs 2.34 -> 1.40 ms; =0 off (A/B)
            if (grf256)
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(gx) * ntile_bound * kWg, kWg), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
            else
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(gx) * ntile_bound * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
        } else {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(gx) * ntile_bound * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(L32_SG8_SIZE)]] { body(it); });
        }
    });
}

// the trunk GEMM: out[t][r] (+)= W[r] . x[t] for one S_K matrix [rows, K] and N float token rows, tiles of TN tokens x 128 weight rows (the grouped expert kernel with the pair list replaced by the token range)
template <int JN, int TN, int CB>
void launch_trunk(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accum, cudaStream_t s) {
    const int gx = (rows + kBmr - 1) / kBmr;
    const int ntt = (N + TN - 1) / TN;
    auto& q = strata::sy::queue_of(s);
    const size_t smem = Smem::bytes(TN);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem), h);
        auto body = [=](sycl::nd_item<1> it) {
            const sy::Blk b{it};
            const int bx = b.bid() % gx, t = b.bid() / gx;
            const int first = t * TN, nt = sycl::min(TN, N - first);
            Smem sm(lm.get_multi_ptr<sycl::access::decorated::no>().get(), TN);
            const int row0 = bx * kBmr;
            switch (code) {
            case 2: tile_body<2, true, JN, TN, CB>(b, sm, W, rows, K, x, out, nullptr, nt, 1, row0, 0, out_stride, accum, first); break;
            case 3: tile_body<3, true, JN, TN, CB>(b, sm, W, rows, K, x, out, nullptr, nt, 1, row0, 0, out_stride, accum, first); break;
            case 4: tile_body<4, true, JN, TN, CB>(b, sm, W, rows, K, x, out, nullptr, nt, 1, row0, 0, out_stride, accum, first); break;
            case 5: tile_body<5, true, JN, TN, CB>(b, sm, W, rows, K, x, out, nullptr, nt, 1, row0, 0, out_stride, accum, first); break;
            case 6: tile_body<6, true, JN, TN, CB>(b, sm, W, rows, K, x, out, nullptr, nt, 1, row0, 0, out_stride, accum, first); break;
            default: tile_body<8, true, JN, TN, 8>(b, sm, W, rows, K, x, out, nullptr, nt, 1, row0, 0, out_stride, accum, first); break;
            }
        };
        const size_t total = static_cast<size_t>(gx) * ntt * kWg;
        if constexpr (JN == 16) {
            static const bool grf256 = !std::getenv("STRATA_L32_MOE_GRF") || std::atoi(std::getenv("STRATA_L32_MOE_GRF")) != 0;
            if (grf256)
                h.parallel_for(sycl::nd_range<1>(total, kWg), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
            else
                h.parallel_for(sycl::nd_range<1>(total, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
        } else {
            h.parallel_for(sycl::nd_range<1>(total, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(L32_SG8_SIZE)]] { body(it); });
        }
    });
}

// which joint_matrix sub-group width the device has: 16 (Battlemage and later, PVC), 8 (Alchemist), 0 (none)
int xmx_width(cudaStream_t s) {
    static int cache[64];
    static bool done[64];
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 63;
    if (done[dev]) return cache[dev];
    int w = 0;
    if (const char* e = std::getenv("STRATA_L32_MOE_XMX")) {   // 0: off, 8 / 16: force a width (tests)
        const int v = std::atoi(e);
        w = (v == 8 || v == 16) ? v : 0;
    } else {
#if L32_HAVE_JM
        namespace exp = sycl::ext::oneapi::experimental;
        const auto arch = strata::sy::queue_of(s).get_device().get_info<exp::info::device::architecture>();
        switch (arch) {
        case exp::architecture::intel_gpu_bmg_g21:
        case exp::architecture::intel_gpu_bmg_g31:
        case exp::architecture::intel_gpu_pvc:
        case exp::architecture::intel_gpu_lnl_m:
            w = 16;
            break;
        default: w = 0; break;   // Alchemist: only on request (STRATA_L32_MOE_XMX=8) until the build carries its AOT image
        }
#endif
    }
    done[dev] = true;
    cache[dev] = w;
    return w;
}

// pairs per tile for a batch of P pairs over n_exp experts: 0 = the scalar kernel (no XMX on the device, or too few pairs per expert for the decode of the weights to pay: measured on the B70, 4 pairs per
// expert are no faster than the scalar kernel), else 16 or 32 (32 from 24 pairs per expert: the decode of a weight tile is shared by more pairs).  The tile list of moe_tc_route uses the same answer.
// STRATA_L32_MOE_XMX_MIN (pairs per expert, default 6; an explicit STRATA_L32_MOE_XMX switches the minimum off) and STRATA_L32_MOE_TN (16 / 32) override.
int xmx_plan(int P, int n_exp, cudaStream_t s) {
    if (xmx_width(s) == 0) return 0;
    static const int force_tn = std::getenv("STRATA_L32_MOE_TN") ? std::atoi(std::getenv("STRATA_L32_MOE_TN")) : 0;
    static const int min_avg = std::getenv("STRATA_L32_MOE_XMX_MIN") ? std::atoi(std::getenv("STRATA_L32_MOE_XMX_MIN")) : (std::getenv("STRATA_L32_MOE_XMX") ? 0 : 6);
    const int avg = P / std::max(1, n_exp);
    if (avg < min_avg) return 0;
    if (force_tn == 16 || force_tn == 32) return force_tn;
    return avg >= 24 ? 32 : 16;
}

}  // namespace

// a Battlemage / PVC / Lunar Lake class device (what the decode kernels of ling32_sy_k_moe.cpp tune for); independent of STRATA_L32_MOE_XMX
int moe_is_xe2(cudaStream_t s) {
#if L32_HAVE_JM
    static int cache[64];
    static bool done[64];
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 63;
    if (!done[dev]) {
        namespace exp = sycl::ext::oneapi::experimental;
        const auto arch = strata::sy::queue_of(s).get_device().get_info<exp::info::device::architecture>();
        cache[dev] = (arch == exp::architecture::intel_gpu_bmg_g21 || arch == exp::architecture::intel_gpu_bmg_g31 || arch == exp::architecture::intel_gpu_pvc || arch == exp::architecture::intel_gpu_lnl_m) ? 1 : 0;
        done[dev] = true;
    }
    return cache[dev];
#else
    (void)s;
    return 0;
#endif
}

// the tile width of moe_tc_route's tile list (16 unless the XMX kernel takes 32-pair tiles)
int moe_xmx_tile(int P, int n_exp, cudaStream_t s) {
    const int tn = xmx_plan(P, n_exp, s);
    return tn ? tn : 16;
}

// defined here, called by moe_tc_gu / moe_tc_dn of ling32_sy_k_moe.cpp: true when the XMX kernel ran
bool moe_xmx_try(bool dn, const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out,
                 cudaStream_t s) {
    if ((K & 255) != 0) return false;   // cannot happen for S_K matrices; moe_tc_route tiles by moe_xmx_tile either way
    const int tn = xmx_plan(P, w.n_exp, s);
    if (tn == 0) return false;
    const int width = xmx_width(s);
    // chunks of 8 weights per thread whose loads are in flight together: 8 (all of a 64-group) or 4; STRATA_L32_MOE_XCH overrides (default: 4 on the 16-wide devices, whose registers are twice as
    // costly per value, 8 on Alchemist)
    static const int xch_env = std::getenv("STRATA_L32_MOE_XCH") ? std::atoi(std::getenv("STRATA_L32_MOE_XCH")) : 0;
    const int cb = xch_env == 4 || xch_env == 8 ? xch_env : (width == 16 ? 4 : 8);
#define L32_LAUNCH(DNV, JNV, TNV, CBV) launch_xmx<DNV, JNV, TNV, CBV>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s)
#define L32_PICK_CB(DNV, JNV, TNV) do { if (cb == 8) L32_LAUNCH(DNV, JNV, TNV, 8); else L32_LAUNCH(DNV, JNV, TNV, 4); } while (0)
    if (width == 16) {
        if (dn) { if (tn == 32) L32_PICK_CB(true, 16, 32); else L32_PICK_CB(true, 16, 16); }
        else { if (tn == 32) L32_PICK_CB(false, 16, 32); else L32_PICK_CB(false, 16, 16); }
    } else {
        if (dn) { if (tn == 32) L32_PICK_CB(true, 8, 32); else L32_PICK_CB(true, 8, 16); }
        else { if (tn == 32) L32_PICK_CB(false, 8, 32); else L32_PICK_CB(false, 8, 16); }
    }
#undef L32_PICK_CB
#undef L32_LAUNCH
    return true;
}

// the trunk projections of a prefill chunk on XMX (called by gemm_sk_tc of ling32_sy_k_trunk.cpp): true when the XMX kernel ran.  N >= STRATA_L32_TRUNK_XMX_MIN tokens (default 32), tiles of 32 tokens
// from 24 tokens on (16 below); STRATA_L32_TRUNK_XMX=0 turns it off.  Same device rule as the experts: Battlemage-class automatically, Alchemist with STRATA_L32_MOE_XMX=8.
bool trunk_xmx_try(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    static const int off = std::getenv("STRATA_L32_TRUNK_XMX") ? std::atoi(std::getenv("STRATA_L32_TRUNK_XMX")) : 1;
    static const int nmin = std::getenv("STRATA_L32_TRUNK_XMX_MIN") ? std::atoi(std::getenv("STRATA_L32_TRUNK_XMX_MIN")) : 32;
    if (!off || (K & 255) != 0 || N < nmin || N < 1) return false;
    const int width = xmx_width(s);
    if (width == 0) return false;
    static const int xch_env = std::getenv("STRATA_L32_MOE_XCH") ? std::atoi(std::getenv("STRATA_L32_MOE_XCH")) : 0;
    const int cb = xch_env == 4 || xch_env == 8 ? xch_env : (width == 16 ? 4 : 8);
    const bool big = N >= 24;
    // work-groups of the launch: with fewer than STRATA_L32_TRUNK_XMX_TILES (default 128) the scalar GEMV wins (A750: [2560 x 4096] at N = 128 has 80 tiles and is 0.86x, [6144 x 2560] has 192 and is 1.6x)
    static const int tmin = std::getenv("STRATA_L32_TRUNK_XMX_TILES") ? std::atoi(std::getenv("STRATA_L32_TRUNK_XMX_TILES")) : 128;
    if (static_cast<long>((rows + kBmr - 1) / kBmr) * ((N + (big ? 32 : 16) - 1) / (big ? 32 : 16)) < tmin) return false;
#define L32_TR(JNV, TNV, CBV) launch_trunk<JNV, TNV, CBV>(W, code, rows, K, x, N, out, out_stride, accumulate, s)
    if (width == 16) {
        if (big) { if (cb == 8) L32_TR(16, 32, 8); else L32_TR(16, 32, 4); }
        else { if (cb == 8) L32_TR(16, 16, 8); else L32_TR(16, 16, 4); }
    } else {
        if (big) { if (cb == 8) L32_TR(8, 32, 8); else L32_TR(8, 32, 4); }
        else { if (cb == 8) L32_TR(8, 16, 8); else L32_TR(8, 16, 4); }
    }
#undef L32_TR
    return true;
}

}  // namespace strata::ling32::gpu
