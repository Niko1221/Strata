// src/ling32/sycl/ling32_sy_k_moe_xmx.cpp - the grouped-by-expert routed-expert GEMMs (moe_tc_gu / moe_tc_dn) on the XMX engines of Intel GPUs (joint_matrix, fp16 operands, fp32 accumulation).
//
// Same arithmetic idea as the CUDA kernels of ling32_moe_tc.cu (exact weights, hi + lo activations, group scale on the fp32 sums):
//   * a tile is up to 16 (token, expert) pairs of ONE expert against 128 weight rows per work-group; the work-group walks the K dimension superblock by superblock;
//   * the weights of each 64-group of a superblock are decoded (16-bit loads) to fp16 integers (2q - (2^b - 1) for S2..S6, int8
//     for S8: exact) in the VNNI-2 packed layout of the B operand (the group scale carries the factor 1/2 of the S2..S6 codes);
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

constexpr int kTn = 16;      // pairs per tile (the tile list of moe_tc_route)
constexpr int kBmr = 128;    // weight rows per work-group
constexpr int kWg = 128;     // work-group size
constexpr int kLdb = kBmr * 2 + 8;   // halves between VNNI rows of the B tile (a multiple of 8, not of 32 banks)
constexpr int kXld = 72;     // halves per activation row of the A tiles

// shared memory of one work-group, carved from one char array
struct Smem {
    uint16_t* sB;     // [32][kLdb] halves: VNNI-2 packed weights of the group, element (k, row) at (k >> 1) * kLdb + row * 2 + (k & 1)
    uint16_t* sXh;    // [16][kXld] halves
    uint16_t* sXl;    // [16][kXld]
    float* sC;        // [nsg][16][JN] floats, aliases sB (used after the last group)
    float* sIsc;      // [16]
    float* sEff;      // [kBmr]
    int* sPairs;      // [16]
    static constexpr size_t bytes(int jn) {
        return size_t(32) * kLdb * 2 + size_t(2) * 16 * kXld * 2 + 16 * 4 + kBmr * 4 + 16 * 4 + 64;
    }
    explicit Smem(char* p, int jn) {
        sB = reinterpret_cast<uint16_t*>(p); p += size_t(32) * kLdb * 2;
        sXh = reinterpret_cast<uint16_t*>(p); p += size_t(16) * kXld * 2;
        sXl = reinterpret_cast<uint16_t*>(p); p += size_t(16) * kXld * 2;
        sC = reinterpret_cast<float*>(sB);   // the result tiles reuse the weight tile after the last group
        sIsc = reinterpret_cast<float*>(p); p += 16 * 4;
        sEff = reinterpret_cast<float*>(p); p += kBmr * 4;
        sPairs = reinterpret_cast<int*>(p);
    }
};

inline uint32_t pack2(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

// 8 weights idx0 .. idx0 + 7 (idx0 % 8 == 0) of a superblock payload (pl even-aligned: 16-bit loads from global memory, the rows stay in cache) as 4 packed fp16 pairs: 2q - (2^b - 1) for S2..S6, int8 for S8 (exact in fp16)
template <int CODE>
inline void decode8(const uint8_t* pl, int idx0, uint32_t out[4]) {
    auto rd16 = [&](int off) -> uint32_t { return *reinterpret_cast<const uint16_t*>(pl + off); };
    int q[8];
    if (CODE == 8) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = rd16(idx0 + 2 * i);
            q[2 * i] = static_cast<int8_t>(v & 0xFFu);
            q[2 * i + 1] = static_cast<int8_t>(v >> 8);
        }
    } else if (CODE == 2 || CODE == 3) {
        const uint32_t v = rd16(idx0 >> 2);
        for (int j = 0; j < 8; ++j) q[j] = (v >> (2 * j)) & 3u;
        if (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            for (int j = 0; j < 8; ++j) q[j] |= ((hb >> j) & 1u) << 2;
        }
    } else {
        const uint32_t v0 = rd16(idx0 >> 1), v1 = rd16((idx0 >> 1) + 2);
        for (int j = 0; j < 4; ++j) {
            q[j] = (v0 >> (4 * j)) & 15u;
            q[4 + j] = (v1 >> (4 * j)) & 15u;
        }
        if (CODE == 5) {
            const uint32_t hb = pl[128 + (idx0 >> 3)];
            for (int j = 0; j < 8; ++j) q[j] |= ((hb >> j) & 1u) << 4;
        } else if (CODE == 6) {
            const uint32_t h = rd16(128 + (idx0 >> 2));
            for (int j = 0; j < 8; ++j) q[j] |= ((h >> (2 * j)) & 3u) << 4;
        }
    }
    constexpr int kC = CODE == 2 ? 3 : CODE == 3 ? 7 : CODE == 4 ? 15 : CODE == 5 ? 31 : 63;
    uint16_t h[8];
    for (int j = 0; j < 8; ++j) h[j] = sy::f2h(static_cast<float>(CODE == 8 ? q[j] : 2 * q[j] - kC));
    for (int j = 0; j < 4; ++j) out[j] = pack2(h[2 * j], h[2 * j + 1]);
}


// phase A of one 64-group: weights of the 128 rows into sB, per-row scale into sEff, the activations of the pairs split into sXh / sXl and the pair scales into sIsc
template <int CODE>
inline void phase_a(const sy::Blk& b, Smem& sm, const uint8_t* wbase, int rows, int nsb, int row0, int sb, int g, int dbg, const float* xp_row, bool x_ok, int pr, int kk8) {
    constexpr int SBB = sy::Sk<CODE>::kBytes;
    const int tid = b.tid();
    const uintptr_t base = reinterpret_cast<uintptr_t>(wbase);
    if (!(dbg & 1)) {
        for (int c = 0; c < kBmr * 8 / kWg; ++c) {
            const int chunk = tid + c * kWg, r = chunk >> 3, q8 = chunk & 7;
            const int grow = row0 + r < rows ? row0 + r : row0;
            const uint8_t* pl = wbase + (static_cast<size_t>(grow) * nsb + sb) * SBB + 6;
            uint32_t wq[4];
            decode8<CODE>(pl, g * 64 + q8 * 8, wq);
            uint32_t* sB32 = reinterpret_cast<uint32_t*>(sm.sB);
            for (int j = 0; j < 4; ++j) sB32[(q8 * 4 + j) * (kLdb / 2) + r] = wq[j];
        }
    }
    if (tid < kBmr) {
        const int grow = row0 + tid < rows ? row0 + tid : row0;
        const uint8_t* rb = wbase + (static_cast<size_t>(grow) * nsb + sb) * SBB;
        const float Dh = sy::h2f(static_cast<uint16_t>(*reinterpret_cast<const uint16_t*>(rb)));
        sm.sEff[tid] = (row0 + tid < rows) ? Dh * (static_cast<float>(rb[2 + g]) / 255.0f) * (CODE == 8 ? 1.0f : 0.5f) : 0.0f;
    }
    if (!(dbg & 2)) {
        float v[8];
        const float* xp = xp_row + (sb * 4 + g) * 64 + kk8;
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
        for (int i = 0; i < 8; ++i) {
            const float s = v[i] * sc;
            const uint16_t hi = sy::f2h(s);
            const uint16_t lo = sy::f2h(s - sy::h2f(hi));
            sm.sXh[pr * kXld + kk8 + i] = hi;
            sm.sXl[pr * kXld + kk8 + i] = lo;
        }
    }
}

// the body of one tile for one weight code
template <int CODE, bool DN, int JN>
inline void tile_body(const sy::Blk& b, Smem& sm, const uint8_t* wbase, int rows, int K, const float* x, float* out, const int* pairs, int nt, int top_k, int row0, int dbg) {
    constexpr bool kJm = (JN == 16 && L32_PASS_JM16) || (JN == 8 && L32_PASS_JM8);
    const int tid = b.tid(), nsb = K >> 8;
    const int sgi = tid / JN, lane = tid % JN;
    if (tid < kTn) sm.sPairs[tid] = tid < nt ? pairs[tid] : 0;
    b.sync();
    // the activation chunk of this thread: pair pr, 8 consecutive k
    const int pr = tid >> 3, kk8 = (tid & 7) * 8;
    const size_t xrow = static_cast<size_t>(DN ? sm.sPairs[pr] : sm.sPairs[pr] / top_k);
    const bool x_ok = pr < nt;
    const float* xp_row = x + xrow * K;
    const int rbase = sgi * JN;
    float* sCs = sm.sC + sgi * 16 * JN;
    if constexpr (kJm) {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        auto sg = b.it.get_sub_group();
        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, JN> t0, t1, c0, c1;
        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, JN, jm::layout::ext_intel_packed> bm;
        jm::joint_matrix_fill(sg, t0, 0.0f);
        jm::joint_matrix_fill(sg, t1, 0.0f);
        auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sB));
        auto pH = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sXh));
        auto pL = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sXl));
        for (int sb = 0; sb < nsb; ++sb) {
            for (int g = 0; g < 4; ++g) {
                phase_a<CODE>(b, sm, wbase, rows, nsb, row0, sb, g, dbg, xp_row, x_ok, pr, kk8);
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
        auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCs);
        jm::joint_matrix_store(sg, t0, pC, JN, jm::layout::row_major);
        jm::joint_matrix_store(sg, t1, pC + 8 * JN, JN, jm::layout::row_major);
        sycl::group_barrier(sg);
        const int row = row0 + rbase + lane;
        if (row < rows)
            for (int m = 0; m < kTn; ++m)
                if (m < nt) out[static_cast<size_t>(pairs[m]) * rows + row] = sCs[m * JN + lane];
    } else {
        float tot[kTn];
        for (int m = 0; m < kTn; ++m) tot[m] = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            for (int g = 0; g < 4; ++g) {
                phase_a<CODE>(b, sm, wbase, rows, nsb, row0, sb, g, dbg, xp_row, x_ok, pr, kk8);
                b.sync();
                float cg[kTn];
                for (int m = 0; m < kTn; ++m) cg[m] = 0.0f;
                for (int k = 0; k < 64; ++k) {
                    const float w = sy::h2f(sm.sB[(k >> 1) * kLdb + (rbase + lane) * 2 + (k & 1)]);
                    for (int m = 0; m < kTn; ++m) cg[m] += w * sy::h2f(sm.sXh[m * kXld + k]) + w * sy::h2f(sm.sXl[m * kXld + k]);
                }
                const float eff = sm.sEff[rbase + lane];
                for (int m = 0; m < kTn; ++m) tot[m] += (eff * sm.sIsc[m]) * cg[m];
                b.sync();
            }
        }
        const int row = row0 + rbase + lane;
        if (row < rows)
            for (int m = 0; m < kTn; ++m)
                if (m < nt) out[static_cast<size_t>(pairs[m]) * rows + row] = tot[m];
    }
    (void)sCs;
}

template <bool DN, int JN>
void launch_xmx(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out,
                cudaStream_t s) {
    const int gx = (rows + kBmr - 1) / kBmr;
    const int ntile_bound = std::min(w.max_tiles, (P + kTn - 1) / kTn + std::min(w.n_exp, P));
    const int* perm = w.perm;
    const int *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *tile_e = w.tile_e, *tile_j = w.tile_j, *ntiles = w.ntiles;
    auto& q = strata::sy::queue_of(s);
    const size_t smem = Smem::bytes(JN);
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
            const int first = exp_start[e] + j * kTn, nt = sycl::min(kTn, exp_cnt[e] - j * kTn);
            const int code = DN ? d.dn_code : d.gu_code;
            const uint8_t* wbase = slab + (DN ? d.dn_off : rows);
            Smem sm(lm.get_multi_ptr<sycl::access::decorated::no>().get(), JN);
            const int row0 = bx * kBmr;
            switch (code) {
            case 2: tile_body<2, DN, JN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg); break;
            case 3: tile_body<3, DN, JN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg); break;
            case 4: tile_body<4, DN, JN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg); break;
            case 5: tile_body<5, DN, JN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg); break;
            case 6: tile_body<6, DN, JN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg); break;
            default: tile_body<8, DN, JN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, dbg); break;
            }
        };
        if constexpr (JN == 16) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(gx) * ntile_bound * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
        } else {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(gx) * ntile_bound * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(L32_SG8_SIZE)]] { body(it); });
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

}  // namespace

// defined here, called by moe_tc_gu / moe_tc_dn of ling32_sy_k_moe.cpp: true when the XMX kernel ran
bool moe_xmx_try(bool dn, const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out,
                 cudaStream_t s) {
    if ((K & 255) != 0) return false;
    const int width = xmx_width(s);
    if (width == 16) {
        if (dn) launch_xmx<true, 16>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s);
        else launch_xmx<false, 16>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s);
        return true;
    }
    if (width == 8) {
        if (dn) launch_xmx<true, 8>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s);
        else launch_xmx<false, 8>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s);
        return true;
    }
    return false;
}

}  // namespace strata::ling32::gpu
