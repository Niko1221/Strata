// src/ling32/sycl/ling32_sy_k_mla_exp.cpp - EXPANDED-form MLA attention for long prefill chunks on Intel GPUs (SYCL), the port of ling32_mla_exp.cu.   Owner: L32-SY-MLA.
//
// The absorbed form (q_abs . c, 576-deep scores, 512-wide value) costs 2 x (576 + 512) flops per (query, key, head); the expanded form projects the latent cache once per chunk into per-head keys
// K_nope = c . wk_b^T (128 wide) and values V = c . wv_b^T (128 wide) and runs attention with 192-deep scores (128 nope + 64 rope, the rope part is the shared k_pe) and a 128-wide value: 640 flops
// per pair (3.4x fewer), plus the projection.  Numerics as in the CUDA kernel: every fp32 operand is split into fp16 hi + lo (x = hi + lo / 2048, hi = fp16(x), lo = fp16((x - hi) 2048)); a product is
// hi hi + (hi lo + lo hi) / 2048 accumulated in fp32 (~2^-22 per product, like an fp32 FMA chain).  The BF16 weights are converted once to fp16 x 256 (exact) in the packed (VNNI-2) layout of the B operand.
//
// Structure (all kernels use 16-wide sub-groups; the matrix products are joint_matrix 8x16x16 on Battlemage / PVC, and a plain per-lane loop with the SAME tile layout everywhere else, so the logic
// is testable on any Intel GPU; mla_exp_ok() only says yes when the XMX engines exist, unless LING32_SY_MLA_EXP=1 forces the plain loop for tests):
//   convert  bf16 wk_b / wv_b [H][128][512] -> fp16 x 256 packed [H][256 k-pairs][128 outputs x 2]   (element (k, n) at (k >> 1) * 256 + 2 n + (k & 1))
//   qprep    q [N][H][192] fp32 -> hi / lo planes [H][NP][192] fp16 (rows beyond N zero), NP = N rounded up to 64
//   proj     per slab of S keys: grid (S / 32, H), 256 threads = 16 sub-groups, sub-group w = 16 of the 256 outputs (K_nope for w < 8, V for w >= 8) x 32 keys: C = c_hi W + c_lo W / 2048 over K = 512.
//            Output: K planes (hi, lo) packed as B operand [H][96 d-pairs][S keys x 2] (rows 0..63 K_nope, 64..95 k_pe from the cache), V planes packed [H][S / 2 key-pairs][128 dims x 2].
//   attn     per slab: grid (NP / 64, H), 256 threads, sub-group w = (M tile w & 7 of 8 query rows) x (N tile / dim half w >> 3).  Per tile of 32 keys: K, V tiles to shared memory; scores
//            S = Q K^T (3 DPAS per product); online softmax on the fp32 scores in shared memory (4 threads per row), P as hi / lo A tiles; O += P V (3 DPAS per product) in registers
//            (main + cross accumulators); the (O, m, l) state of the rows goes to global memory between slabs.
//   final    out = O / l * sigmoid(gate)
// A row's arithmetic depends only on its own keys in 32-key tiles counted from key 0, so the result does not depend on the chunking of the prompt.
#include "ling32_sy.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define L32X_HAVE_JM 1
#else
#define L32X_HAVE_JM 0
#endif

#if L32X_HAVE_JM && defined(__SYCL_DEVICE_ONLY__)
#if (defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__) && __SYCL_TARGET_INTEL_GPU_LNL_M__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_PTL_H__) && __SYCL_TARGET_INTEL_GPU_PTL_H__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_U__) && __SYCL_TARGET_INTEL_GPU_PTL_U__ == 1) || (defined(__SYCL_TARGET_INTEL_GPU_PVC__) && __SYCL_TARGET_INTEL_GPU_PVC__ == 1)
#define L32X_PASS_JM16 1
#endif
#endif
#ifndef L32X_PASS_JM16
#define L32X_PASS_JM16 0
#endif

namespace strata::ling32::gpu {
namespace {

constexpr int kNope = 128, kRope = 64, kQK = 192, kVD = 128, kR = 512;
constexpr int kBM = 64;        // query rows per attention work-group
constexpr int kBK = 32;        // keys per attention tile
constexpr int kThreads = 256;
constexpr int kLdK = 72;       // halves per packed K row (32 keys x 2 + 8)
constexpr int kLdV = 264;      // halves per packed V row (128 dims x 2 + 8)
constexpr int kLdP = 40;       // halves per P row (32 keys + 8)
constexpr int kLdS = 36;       // floats per score row
constexpr int kLdA = 72;       // projection: halves per A row (64 + 8)
constexpr int kLdR = 264;      // projection: floats per result row (256 + 8)
constexpr float kInv2048 = 1.0f / 2048.0f;
constexpr float kNeg = -3.0e38f;

using sy::f2h;
using sy::h2f;

inline void split_h(float x, uint16_t& hi, uint16_t& lo) {
    hi = f2h(x);
    lo = f2h((x - h2f(hi)) * 2048.0f);
}
inline uint32_t pack2(uint16_t lo16, uint16_t hi16) { return static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16); }

#if L32X_PASS_JM16
namespace jm = sycl::ext::oneapi::experimental::matrix;
#endif

// ---------------------------------------------------------------------------------------------------- 8x16x16 tile operations: joint_matrix (J = true) or a plain per-lane loop with the same layout (J = false)
// accumulator 8 x 16 fp32: lane = column (the 16 lanes), element i = row i
template <bool J> struct Acc;
template <> struct Acc<false> { float v[8]; };
#if L32X_PASS_JM16
template <> struct Acc<true> { jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> m; };
#endif
// A operand 8 x 16 halves row-major; B operand 16 x 16 halves in the packed (VNNI-2) layout: element (k, n) at (k >> 1) * ld + 2 n + (k & 1)
template <bool J> struct AOp;
template <> struct AOp<false> { const uint16_t* p; int ld; };
template <bool J> struct BOp;
template <> struct BOp<false> { const uint16_t* p; int ld; };
#if L32X_PASS_JM16
template <> struct AOp<true> { jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> m; };
template <> struct BOp<true> { jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> m; };
#endif

template <bool J> inline void acc_fill(const sy::Blk& b, Acc<J>& c, float x) {
    if constexpr (J) {
#if L32X_PASS_JM16
        jm::joint_matrix_fill(b.it.get_sub_group(), c.m, x);
#endif
    } else {
        for (int i = 0; i < 8; ++i) c.v[i] = x;
    }
}
template <bool J, sycl::access::address_space AS> inline void acc_load(const sy::Blk& b, Acc<J>& c, const float* p, int ld) {
    if constexpr (J) {
#if L32X_PASS_JM16
        auto mp = sycl::address_space_cast<AS, sycl::access::decorated::no>(const_cast<float*>(p));
        jm::joint_matrix_load(b.it.get_sub_group(), c.m, mp, ld, jm::layout::row_major);
#endif
    } else {
        const int ln = b.lane();
        for (int i = 0; i < 8; ++i) c.v[i] = p[static_cast<size_t>(i) * ld + ln];
    }
}
template <bool J, sycl::access::address_space AS> inline void acc_store(const sy::Blk& b, Acc<J>& c, float* p, int ld) {
    if constexpr (J) {
#if L32X_PASS_JM16
        auto mp = sycl::address_space_cast<AS, sycl::access::decorated::no>(p);
        jm::joint_matrix_store(b.it.get_sub_group(), c.m, mp, ld, jm::layout::row_major);
#endif
    } else {
        const int ln = b.lane();
        for (int i = 0; i < 8; ++i) p[static_cast<size_t>(i) * ld + ln] = c.v[i];
    }
}
template <bool J, class F> inline void acc_apply(const sy::Blk& b, Acc<J>& c, F f) {   // f(float& x, int row)
    if constexpr (J) {
#if L32X_PASS_JM16
        int r = 0;
        jm::joint_matrix_apply(b.it.get_sub_group(), c.m, [&](float& x) { f(x, r); ++r; });
#endif
    } else {
        for (int i = 0; i < 8; ++i) f(c.v[i], i);
    }
}
template <bool J, class F> inline void acc_apply2(const sy::Blk& b, Acc<J>& c, Acc<J>& d, F f) {   // f(float& x, float& y, int row)
    if constexpr (J) {
#if L32X_PASS_JM16
        int r = 0;
        jm::joint_matrix_apply(b.it.get_sub_group(), c.m, d.m, [&](float& x, float& y) { f(x, y, r); ++r; });
#endif
    } else {
        for (int i = 0; i < 8; ++i) f(c.v[i], d.v[i], i);
    }
}
template <bool J, sycl::access::address_space AS> inline void a_load(const sy::Blk& b, AOp<J>& a, const uint16_t* p, int ld) {
    if constexpr (J) {
#if L32X_PASS_JM16
        auto mp = sycl::address_space_cast<AS, sycl::access::decorated::no>(const_cast<sycl::half*>(reinterpret_cast<const sycl::half*>(p)));
        jm::joint_matrix_load(b.it.get_sub_group(), a.m, mp, ld);
#endif
    } else {
        a.p = p;
        a.ld = ld;
    }
}
template <bool J, sycl::access::address_space AS> inline void b_load(const sy::Blk& b, BOp<J>& bm, const uint16_t* p, int ld) {
    if constexpr (J) {
#if L32X_PASS_JM16
        auto mp = sycl::address_space_cast<AS, sycl::access::decorated::no>(const_cast<sycl::half*>(reinterpret_cast<const sycl::half*>(p)));
        jm::joint_matrix_load(b.it.get_sub_group(), bm.m, mp, ld);
#endif
    } else {
        bm.p = p;
        bm.ld = ld;
    }
}
template <bool J> inline void mad(const sy::Blk& b, Acc<J>& c, const AOp<J>& a, const BOp<J>& bm) {
    if constexpr (J) {
#if L32X_PASS_JM16
        jm::joint_matrix_mad(b.it.get_sub_group(), c.m, a.m, bm.m, c.m);
#endif
    } else {
        const int ln = b.lane();
        for (int i = 0; i < 8; ++i) {
            float s = 0.0f;
            for (int k = 0; k < 16; ++k) s += h2f(a.p[i * a.ld + k]) * h2f(bm.p[(k >> 1) * bm.ld + ln * 2 + (k & 1)]);
            c.v[i] += s;
        }
    }
}

constexpr auto kLoc = sycl::access::address_space::local_space;
constexpr auto kGlb = sycl::access::address_space::global_space;

// kernel launch with 16-wide sub-groups
template <class F>
inline void launch16(cudaStream_t s, int grid, int block, size_t smem, F f) {
    auto& q = strata::sy::queue_of(s);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            f(sy::Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// ---------------------------------------------------------------------------------------------------- weights: BF16 [H][128][512] -> fp16 x 256, packed [H][256][256]
void convert_weights(const uint16_t* in, size_t n, uint16_t* out, cudaStream_t s) {
    const size_t per_head = static_cast<size_t>(kNope) * kR;
    if (n % per_head != 0) {
        std::fprintf(stderr, "ling32 (SYCL): mla_exp_convert_weights: %zu elements are not a whole number of [128][512] heads\n", n);
        std::abort();
    }
    auto& q = strata::sy::queue_of(s);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            const size_t i = id[0], hh = i / per_head, rem = i - hh * per_head;
            const int d = static_cast<int>(rem / kR), k = static_cast<int>(rem % kR);
            const float f = sycl::bit_cast<float>(static_cast<uint32_t>(in[i]) << 16) * 256.0f;
            out[hh * per_head + static_cast<size_t>(k >> 1) * 256 + d * 2 + (k & 1)] = f2h(f);
        });
    });
}

// ---------------------------------------------------------------------------------------------------- q -> hi / lo planes [H][NP][192]
void qprep(const float* q, uint16_t* Qh, uint16_t* Ql, int N, int NP, int H, cudaStream_t s) {
    launch16(s, NP, kThreads, 0, [=](sy::Blk b, char*) {
        const int t = b.bid();
        for (int idx = b.tid(); idx < H * kQK; idx += kThreads) {
            const int h = idx / kQK, d = idx - h * kQK;
            uint16_t hi = 0, lo = 0;
            if (t < N) split_h(q[(static_cast<size_t>(t) * H + h) * kQK + d], hi, lo);
            const size_t o = (static_cast<size_t>(h) * NP + t) * kQK + d;
            Qh[o] = hi;
            Ql[o] = lo;
        }
    });
}

// ---------------------------------------------------------------------------------------------------- projection of a slab of keys
template <bool K>
void proj(const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, uint32_t* Kh, uint32_t* Kl, uint32_t* Vh, uint32_t* Vl, int H, int S, int k0, int nvalid, cudaStream_t s) {
    constexpr bool J = K && (L32X_PASS_JM16 != 0);
    const int gx = (nvalid + 31) / 32;
    const size_t smem = static_cast<size_t>(2 * 32 * kLdA) * 2 + static_cast<size_t>(32) * kLdR * 4;
    launch16(s, gx * H, kThreads, smem, [=](sy::Blk b, char* sm) {
        uint16_t* Ah = reinterpret_cast<uint16_t*>(sm);
        uint16_t* Al = Ah + 32 * kLdA;
        float* R = reinterpret_cast<float*>(sm + static_cast<size_t>(2 * 32 * kLdA) * 2);
        const int bx = b.bid() % gx, h = b.bid() / gx, tid = b.tid(), w = tid >> 4, kb = bx * 32;
        const uint16_t* W = (w < 8 ? wk16 : wv16) + static_cast<size_t>(h) * 65536 + (w & 7) * 32;   // packed [256 k-pairs][256 halves]; this sub-group's 16 outputs
        Acc<J> a0, a1, a2, a3, x0, x1, x2, x3;
        acc_fill<J>(b, a0, 0.0f); acc_fill<J>(b, a1, 0.0f); acc_fill<J>(b, a2, 0.0f); acc_fill<J>(b, a3, 0.0f);
        acc_fill<J>(b, x0, 0.0f); acc_fill<J>(b, x1, 0.0f); acc_fill<J>(b, x2, 0.0f); acc_fill<J>(b, x3, 0.0f);
        for (int kc = 0; kc < kR / 64; ++kc) {
            b.sync();
            {   // 32 keys x 64 floats of this k chunk, split into hi / lo
                const int key = tid >> 3, c8 = tid & 7;
                float v[8];
                if (kb + key < nvalid) {
                    const float* src = cache + static_cast<size_t>(k0 + kb + key) * lat_stride + kc * 64 + c8 * 8;
                    for (int e = 0; e < 8; ++e) v[e] = src[e];
                } else {
                    for (int e = 0; e < 8; ++e) v[e] = 0.0f;
                }
                for (int e = 0; e < 8; ++e) {
                    uint16_t hi, lo;
                    split_h(v[e], hi, lo);
                    Ah[key * kLdA + c8 * 8 + e] = hi;
                    Al[key * kLdA + c8 * 8 + e] = lo;
                }
            }
            b.sync();
            for (int ks = 0; ks < 4; ++ks) {
                BOp<J> bm;
                b_load<J, kGlb>(b, bm, W + static_cast<size_t>(kc * 32 + ks * 8) * 256, 256);
#define L32X_PROJ_MT(MT, A_, X_)                                                         \
    {                                                                                    \
        AOp<J> ah, al;                                                                   \
        a_load<J, kLoc>(b, ah, Ah + (MT) * 8 * kLdA + ks * 16, kLdA);                    \
        a_load<J, kLoc>(b, al, Al + (MT) * 8 * kLdA + ks * 16, kLdA);                    \
        mad<J>(b, A_, ah, bm);                                                           \
        mad<J>(b, X_, al, bm);                                                           \
    }
                L32X_PROJ_MT(0, a0, x0) L32X_PROJ_MT(1, a1, x1) L32X_PROJ_MT(2, a2, x2) L32X_PROJ_MT(3, a3, x3)
#undef L32X_PROJ_MT
            }
        }
        // result (c_hi W + c_lo W / 2048) / 256 -> shared memory [32 keys][256 outputs]
#define L32X_PROJ_ST(MT, A_, X_)                                                                      \
    acc_apply2<J>(b, A_, X_, [&](float& a, float& x, int) { a = (a + x * kInv2048) * (1.0f / 256.0f); }); \
    acc_store<J, kLoc>(b, A_, R + (MT) * 8 * kLdR + w * 16, kLdR);
        L32X_PROJ_ST(0, a0, x0) L32X_PROJ_ST(1, a1, x1) L32X_PROJ_ST(2, a2, x2) L32X_PROJ_ST(3, a3, x3)
#undef L32X_PROJ_ST
        b.sync();
        uint32_t* kh = Kh + static_cast<size_t>(h) * 96 * S;
        uint32_t* kl = Kl + static_cast<size_t>(h) * 96 * S;
        for (int u = tid; u < 64 * 32; u += kThreads) {   // K_nope: word (d pair p, key) = (d = 2p | d = 2p + 1 << 16)
            const int key = u & 31, p = u >> 5;
            uint16_t h0, l0, h1, l1;
            split_h(R[key * kLdR + 2 * p], h0, l0);
            split_h(R[key * kLdR + 2 * p + 1], h1, l1);
            kh[static_cast<size_t>(p) * S + kb + key] = pack2(h0, h1);
            kl[static_cast<size_t>(p) * S + kb + key] = pack2(l0, l1);
        }
        uint32_t* vh = Vh + static_cast<size_t>(h) * (S / 2) * kVD;
        uint32_t* vl = Vl + static_cast<size_t>(h) * (S / 2) * kVD;
        for (int u = tid; u < 16 * kVD; u += kThreads) {   // V: word (key pair m, dim) = (key = 2m | key = 2m + 1 << 16)
            const int dim = u & 127, m = u >> 7;
            uint16_t h0, l0, h1, l1;
            split_h(R[(2 * m) * kLdR + kNope + dim], h0, l0);
            split_h(R[(2 * m + 1) * kLdR + kNope + dim], h1, l1);
            vh[static_cast<size_t>((kb >> 1) + m) * kVD + dim] = pack2(h0, h1);
            vl[static_cast<size_t>((kb >> 1) + m) * kVD + dim] = pack2(l0, l1);
        }
        for (int u = tid; u < 32 * 32; u += kThreads) {   // k_pe (shared by the heads) -> d pairs 64 .. 95
            const int key = u & 31, p = u >> 5;
            float r0 = 0.0f, r1 = 0.0f;
            if (kb + key < nvalid) {
                const float* src = cache + static_cast<size_t>(k0 + kb + key) * lat_stride + kR + 2 * p;
                r0 = src[0];
                r1 = src[1];
            }
            uint16_t h0, l0, h1, l1;
            split_h(r0, h0, l0);
            split_h(r1, h1, l1);
            kh[static_cast<size_t>(64 + p) * S + kb + key] = pack2(h0, h1);
            kl[static_cast<size_t>(64 + p) * S + kb + key] = pack2(l0, l1);
        }
    });
}

// ---------------------------------------------------------------------------------------------------- attention over one slab
inline constexpr size_t attn_smem_bytes() {
    return static_cast<size_t>(2) * 96 * kLdK * 2 + static_cast<size_t>(2) * 16 * kLdV * 2 + static_cast<size_t>(2) * kBM * kLdP * 2 + static_cast<size_t>(kBM) * kLdS * 4 + kBM * 4 + 64;
}

template <bool K>
void attn(const uint16_t* Qh, const uint16_t* Ql, const uint32_t* Kh, const uint32_t* Kl, const uint32_t* Vh, const uint32_t* Vl, float* Oacc, float* ML, int N, int NP, int H, int pos0, int k0, int S, int nk_valid,
          int first, float scale, cudaStream_t s) {
    constexpr bool J = K && (L32X_PASS_JM16 != 0);
    const int nbx = NP / kBM;
    launch16(s, nbx * H, kThreads, attn_smem_bytes(), [=](sy::Blk b, char* sm) {
        uint16_t* sKh = reinterpret_cast<uint16_t*>(sm);                 // [96][kLdK]
        uint16_t* sKl = sKh + 96 * kLdK;
        uint16_t* sVh = sKl + 96 * kLdK;                                 // [16][kLdV]
        uint16_t* sVl = sVh + 16 * kLdV;
        uint16_t* sPh = sVl + 16 * kLdV;                                 // [64][kLdP]
        uint16_t* sPl = sPh + kBM * kLdP;
        float* sS = reinterpret_cast<float*>(sPl + kBM * kLdP);          // [64][kLdS]
        float* sCorr = sS + kBM * kLdS;                                  // [64]
        const int bx = b.bid() % nbx, h = b.bid() / nbx, tid = b.tid(), w = tid >> 4;
        const int row0 = bx * kBM;
        const int t_last = std::min(N - 1, row0 + kBM - 1);
        const int nvis = std::min(nk_valid, pos0 + t_last + 1 - k0);
        const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
        if (ntiles == 0 && !first) return;
        const int mt = w & 7, nd = w >> 3;
        const int srow = tid >> 2, spart = tid & 3;
        const size_t qrow = static_cast<size_t>(h) * NP + row0 + mt * 8;   // first Q row of this sub-group's M tile
        const uint16_t* qh = Qh + qrow * kQK;
        const uint16_t* ql = Ql + qrow * kQK;
        float* ob = Oacc + (static_cast<size_t>(row0 + mt * 8) * H + h) * kVD + nd * 64;   // O tile base (row stride H * 128)
        const int ldo = H * kVD;

        float m_run = kNeg, l_run = 0.0f;
        Acc<J> oa0, oa1, oa2, oa3, ox0, ox1, ox2, ox3;
        acc_fill<J>(b, ox0, 0.0f); acc_fill<J>(b, ox1, 0.0f); acc_fill<J>(b, ox2, 0.0f); acc_fill<J>(b, ox3, 0.0f);
        if (first) {
            acc_fill<J>(b, oa0, 0.0f); acc_fill<J>(b, oa1, 0.0f); acc_fill<J>(b, oa2, 0.0f); acc_fill<J>(b, oa3, 0.0f);
        } else {
            acc_load<J, kGlb>(b, oa0, ob, ldo); acc_load<J, kGlb>(b, oa1, ob + 16, ldo); acc_load<J, kGlb>(b, oa2, ob + 32, ldo); acc_load<J, kGlb>(b, oa3, ob + 48, ldo);
            const size_t ri = (static_cast<size_t>(row0 + srow) * H + h) * 2;
            m_run = ML[ri];
            l_run = ML[ri + 1];
        }
        const int qpos = pos0 + row0 + srow;    // position of this thread's softmax row
        const bool qvalid = row0 + srow < N;

        for (int j = 0; j < ntiles; ++j) {
            b.sync();   // the tile buffers of the previous tile are free
            // ---- K / V tile (hi, lo) into shared memory: K rows d-pair r, keys 32 j .. 32 j + 31 (64 halves); V is 16 key-pair rows of 256 halves, contiguous
            {
                const sycl::uint4* gkh = reinterpret_cast<const sycl::uint4*>(Kh + static_cast<size_t>(h) * 96 * S);
                const sycl::uint4* gkl = reinterpret_cast<const sycl::uint4*>(Kl + static_cast<size_t>(h) * 96 * S);
                for (int u = tid; u < 96 * 8; u += kThreads) {
                    const int r = u >> 3, c = u & 7;   // 8 chunks of 16 B = 32 words = 32 keys per row
                    const size_t g = (static_cast<size_t>(r) * S + kBK * j) / 4 + c;
                    *reinterpret_cast<sycl::uint4*>(sKh + r * kLdK + c * 8) = gkh[g];
                    *reinterpret_cast<sycl::uint4*>(sKl + r * kLdK + c * 8) = gkl[g];
                }
                const sycl::uint4* gvh = reinterpret_cast<const sycl::uint4*>(Vh + (static_cast<size_t>(h) * (S / 2) + 16 * j) * kVD);
                const sycl::uint4* gvl = reinterpret_cast<const sycl::uint4*>(Vl + (static_cast<size_t>(h) * (S / 2) + 16 * j) * kVD);
                for (int u = tid; u < 16 * 32; u += kThreads) {   // 16 rows x 32 chunks of 16 B
                    const int r = u >> 5, c = u & 31;
                    *reinterpret_cast<sycl::uint4*>(sVh + r * kLdV + c * 8) = gvh[u];
                    *reinterpret_cast<sycl::uint4*>(sVl + r * kLdV + c * 8) = gvl[u];
                }
            }
            b.sync();
            // ---- scores of this sub-group's 8 rows against 16 keys (N tile nd)
            {
                Acc<J> c1, cx;
                acc_fill<J>(b, c1, 0.0f);
                acc_fill<J>(b, cx, 0.0f);
                for (int ks = 0; ks < kQK / 16; ++ks) {
                    AOp<J> ah, al;
                    a_load<J, kGlb>(b, ah, qh + ks * 16, kQK);
                    a_load<J, kGlb>(b, al, ql + ks * 16, kQK);
                    BOp<J> bh, bl;
                    b_load<J, kLoc>(b, bh, sKh + ks * 8 * kLdK + nd * 32, kLdK);
                    b_load<J, kLoc>(b, bl, sKl + ks * 8 * kLdK + nd * 32, kLdK);
                    mad<J>(b, c1, ah, bh);
                    mad<J>(b, cx, ah, bl);
                    mad<J>(b, cx, al, bh);
                }
                acc_apply2<J>(b, c1, cx, [&](float& a, float& x, int) { a = (a + x * kInv2048) * scale; });
                acc_store<J, kLoc>(b, c1, sS + mt * 8 * kLdS + nd * 16, kLdS);
            }
            b.sync();
            // ---- online softmax: thread = (row srow, 8 keys spart * 8 ..)
            {
                float sv[8];
                float mx = kNeg;
                for (int e = 0; e < 8; ++e) {
                    const int key = spart * 8 + e;
                    const int kl_ = kBK * j + key;   // key index in the slab
                    const bool vis = qvalid && kl_ < nk_valid && k0 + kl_ <= qpos;
                    sv[e] = vis ? sS[srow * kLdS + key] : kNeg;
                    mx = sycl::fmax(mx, sv[e]);
                }
                mx = sycl::fmax(mx, b.shfl_xor(mx, 1));
                mx = sycl::fmax(mx, b.shfl_xor(mx, 2));
                const float mn = sycl::fmax(m_run, mx);
                float corr, ps = 0.0f;
                if (mn <= -1.0e38f) {
                    corr = 1.0f;
                    for (int e = 0; e < 8; ++e) sv[e] = 0.0f;
                } else {
                    corr = (m_run <= -1.0e38f) ? 0.0f : sycl::exp(m_run - mn);
                    for (int e = 0; e < 8; ++e) sv[e] = (sv[e] > -1.0e38f) ? sycl::exp(sv[e] - mn) : 0.0f;
                }
                for (int e = 0; e < 8; ++e) ps += sv[e];
                ps += b.shfl_xor(ps, 1);
                ps += b.shfl_xor(ps, 2);
                l_run = l_run * corr + ps;
                m_run = mn;
                for (int e = 0; e < 8; ++e) {
                    uint16_t hi, lo;
                    split_h(sv[e], hi, lo);
                    sPh[srow * kLdP + spart * 8 + e] = hi;
                    sPl[srow * kLdP + spart * 8 + e] = lo;
                }
                if (spart == 0) sCorr[srow] = corr;
            }
            b.sync();
            // ---- O = O corr + P V   (rows mt * 8 .., dims nd * 64 ..)
#define L32X_SCALE(O_) acc_apply<J>(b, O_, [&](float& x, int r) { x *= sCorr[mt * 8 + r]; });
            L32X_SCALE(oa0) L32X_SCALE(oa1) L32X_SCALE(oa2) L32X_SCALE(oa3) L32X_SCALE(ox0) L32X_SCALE(ox1) L32X_SCALE(ox2) L32X_SCALE(ox3)
#undef L32X_SCALE
            for (int ks = 0; ks < kBK / 16; ++ks) {
                AOp<J> ph, pl;
                a_load<J, kLoc>(b, ph, sPh + mt * 8 * kLdP + ks * 16, kLdP);
                a_load<J, kLoc>(b, pl, sPl + mt * 8 * kLdP + ks * 16, kLdP);
#define L32X_PV(JJ, OA_, OX_)                                                                  \
    {                                                                                          \
        BOp<J> vh_, vl_;                                                                       \
        b_load<J, kLoc>(b, vh_, sVh + ks * 8 * kLdV + (nd * 64 + (JJ) * 16) * 2, kLdV);        \
        b_load<J, kLoc>(b, vl_, sVl + ks * 8 * kLdV + (nd * 64 + (JJ) * 16) * 2, kLdV);        \
        mad<J>(b, OA_, ph, vh_);                                                               \
        mad<J>(b, OX_, ph, vl_);                                                               \
        mad<J>(b, OX_, pl, vh_);                                                               \
    }
                L32X_PV(0, oa0, ox0) L32X_PV(1, oa1, ox1) L32X_PV(2, oa2, ox2) L32X_PV(3, oa3, ox3)
#undef L32X_PV
            }
        }
        // ---- state out: O = main + cross / 2048, m, l
#define L32X_OUT(JJ, OA_, OX_)                                                                  \
    acc_apply2<J>(b, OA_, OX_, [&](float& a, float& x, int) { a = a + x * kInv2048; });         \
    acc_store<J, kGlb>(b, OA_, ob + (JJ) * 16, ldo);
        L32X_OUT(0, oa0, ox0) L32X_OUT(1, oa1, ox1) L32X_OUT(2, oa2, ox2) L32X_OUT(3, oa3, ox3)
#undef L32X_OUT
        if (spart == 0) {
            const size_t ri = (static_cast<size_t>(row0 + srow) * H + h) * 2;
            ML[ri] = m_run;
            ML[ri + 1] = l_run;
        }
    });
}

// out[t][h][v] = O / l * sigmoid(gate[t][h]).  grid (N * H), 128 threads
void finalize(const float* Oacc, const float* ML, const float* gate, float* out, int N, int H, cudaStream_t s) {
    launch16(s, N * H, kVD, 0, [=](sy::Blk b, char*) {
        const size_t th = static_cast<size_t>(b.bid());
        const float l = ML[th * 2 + 1];
        const float mult = l > 0.0f ? 1.0f / l : 0.0f;
        const float gv = 1.0f / (1.0f + sycl::exp(-gate[th]));
        out[th * kVD + b.tid()] = Oacc[th * kVD + b.tid()] * mult * gv;
    });
}

// which flavour runs here: 2 = joint_matrix (Battlemage, PVC, Lunar Lake), 1 = plain loops (any device, when forced: LING32_SY_MLA_EXP=1), 0 = not available
int exp_mode(cudaStream_t s) {
    static int cache[64];
    static bool done[64];
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 63;
    if (done[dev]) return cache[dev];
    int mode = 0;
    const char* e = std::getenv("LING32_SY_MLA_EXP");
    const int env = e ? std::atoi(e) : -1;   // 0 off, 1 force plain loops, else auto
#if L32X_HAVE_JM
    namespace exo = sycl::ext::oneapi::experimental;
    switch (strata::sy::queue_of(s).get_device().get_info<exo::info::device::architecture>()) {
    case exo::architecture::intel_gpu_bmg_g21:
    case exo::architecture::intel_gpu_bmg_g31:
    case exo::architecture::intel_gpu_pvc:
    case exo::architecture::intel_gpu_lnl_m: mode = 2; break;
    default: break;
    }
#endif
    if (env == 0) mode = 0;
    else if (env == 1) mode = 1;
    else if (mode == 2 && std::getenv("LING32_SY_MLA_EXP_PLAIN")) mode = 1;
    done[dev] = true;
    cache[dev] = mode;
    return mode;
}

}  // namespace

bool mla_exp_ok(int nope, int rope, int vhead, int kv_lora) { return nope == kNope && rope == kRope && vhead == kVD && kv_lora == kR && exp_mode(0) != 0; }

// workspace for chunks of up to nmax tokens, H heads, slab keys per slab: K planes (hi, lo) [H][96][S] words, V planes [H][S / 2][128] words, Q planes [H][NP][192] halves, O state [NP][H][128], m / l [NP][H][2]
size_t mla_exp_workspace_bytes(int nmax, int H, int slab) {
    const size_t np = (static_cast<size_t>(nmax) + kBM - 1) / kBM * kBM;
    const size_t kv = static_cast<size_t>(H) * slab * (2 * 96 + 2 * (kVD / 2)) * 4;
    const size_t qp = static_cast<size_t>(H) * np * kQK * 2 * 2;
    const size_t st = np * H * (kVD + 2) * 4;
    return kv + qp + st + 4096;
}

void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) { convert_weights(bf16_in, n, fp16_out, s); }

// q [N][H][192] (nope then rope), cache fp32 [kv][lat_stride] (c 512 then k_pe 64), out [N][H][128] (already times sigmoid(gate)).  pos0 = cache position of token 0; the keys are 0 .. pos0 + N - 1.
void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws, size_t ws_bytes,
                     int slab, cudaStream_t s) {
    if (slab <= 0 || (slab % 64) != 0) {
        std::fprintf(stderr, "ling32: expanded MLA slab must be a multiple of 64\n");
        std::abort();
    }
    const int mode = exp_mode(s);
    if (mode == 0) {
        std::fprintf(stderr, "ling32 (SYCL): the expanded MLA prefill needs XMX (or LING32_SY_MLA_EXP=1 for the plain-loop test mode)\n");
        std::abort();
    }
    const int NP = (N + kBM - 1) / kBM * kBM;
    char* p = static_cast<char*>(ws);
    auto carve = [&](size_t bytes) { char* r = p; p += (bytes + 255) / 256 * 256; return r; };
    const size_t kplane = static_cast<size_t>(H) * 96 * slab * 4, vplane = static_cast<size_t>(H) * (slab / 2) * kVD * 4, qplane = static_cast<size_t>(H) * NP * kQK * 2;
    uint32_t* Kh = reinterpret_cast<uint32_t*>(carve(kplane));
    uint32_t* Kl = reinterpret_cast<uint32_t*>(carve(kplane));
    uint32_t* Vh = reinterpret_cast<uint32_t*>(carve(vplane));
    uint32_t* Vl = reinterpret_cast<uint32_t*>(carve(vplane));
    uint16_t* Qh = reinterpret_cast<uint16_t*>(carve(qplane));
    uint16_t* Ql = reinterpret_cast<uint16_t*>(carve(qplane));
    float* Oacc = reinterpret_cast<float*>(carve(static_cast<size_t>(NP) * H * kVD * 4));
    float* ML = reinterpret_cast<float*>(carve(static_cast<size_t>(NP) * H * 2 * 4));
    if (static_cast<size_t>(p - static_cast<char*>(ws)) > ws_bytes) {
        std::fprintf(stderr, "ling32: expanded MLA workspace too small\n");
        std::abort();
    }
    qprep(q, Qh, Ql, N, NP, H, s);
    const int total = pos0 + N;
    for (int k0 = 0; k0 < total; k0 += slab) {
        const int nvalid = std::min(slab, total - k0);
        if (mode == 2) {
            proj<true>(cache, lat_stride, wk16, wv16, Kh, Kl, Vh, Vl, H, slab, k0, nvalid, s);
            attn<true>(Qh, Ql, Kh, Kl, Vh, Vl, Oacc, ML, N, NP, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale, s);
        } else {
            proj<false>(cache, lat_stride, wk16, wv16, Kh, Kl, Vh, Vl, H, slab, k0, nvalid, s);
            attn<false>(Qh, Ql, Kh, Kl, Vh, Vl, Oacc, ML, N, NP, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale, s);
        }
    }
    finalize(Oacc, ML, gate, out, N, H, s);
}

}  // namespace strata::ling32::gpu
