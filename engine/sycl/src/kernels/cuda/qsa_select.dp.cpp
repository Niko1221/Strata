// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#define DPCT_PROFILING_ENABLED
#include "../../qwen4_bmg.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kqp_b70.hpp"
#endif
#include <sycl/sycl.hpp>
#if !defined(STRATA_NO_DG2_XMX) && !defined(STRATA_XMX_SG8_ONLY)   // the joint_matrix block scorer (block_scores_xmx)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif
#include "strata/kprof.hpp"
#include "strata/core/geometry.hpp"
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/emulate.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_select.hpp"
#ifdef STRATA_Q4S_BMG_AOT
#include "strata/kernels/qsa_decode_attn.hpp"
#endif
#include "strata/kernels/gfx_arch.hpp"
#include "strata/sycl_batch_indirect.hpp"

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
// kernel names of the opt-in decode kernels (STRATA_QSA_SCORES_TRANSPOSED, STRATA_QSA_TOPK_SCAN): at namespace scope,
// where a templated launcher can name them
template <int NQ> class qsa_scores_transposed_k;
class qsa_topk_wide_scan_k;
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__dpct_inline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<unsigned int>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__dpct_inline__ void block_scores_kernel(const float *__restrict__ pooled,
                                         const float *__restrict__ dead,
                                         const float *__restrict__ q_idx,
                                         const int32_t *__restrict__ steps,
                                         int64_t max_blocks,
                                         float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t qi = item_ct1.get_group(1);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t)item_ct1.get_group(2) * SCORE_WARPS +
                      (item_ct1.get_local_id(2) >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = item_ct1.get_local_id(2) & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const sycl::float4 k4 =
        *reinterpret_cast<const sycl::float4 *>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const sycl::float4 q4 =
            *reinterpret_cast<const sycl::float4 *>(q + h * IDX_DIM);
        float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() +
                  k4.w() * q4.w();
#pragma unroll
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        for (int o = 16; o > 0; o >>= 1) d +=
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

/*
DPCT1110: The total declared local variable size in device function
block_topk_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void block_topk_kernel(const float *__restrict__ scores,
                                       const int32_t *__restrict__ steps,
                                       int64_t max_blocks, int64_t cap,
                                       int32_t *__restrict__ ids) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &hist = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[256]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_a =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TOPK_T]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_b =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TOPK_T]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_digit = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_above = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int64_t qi = item_ct1.get_group(2);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = item_ct1.get_local_id(2);
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
#pragma unroll
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                &hist[(k >> shift) & 255], w);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (t == 0) {
            int cum = above, d = 255;
#pragma unroll
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    s_a[t] = sel;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
#pragma unroll
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t)(b * R + c);
        } else if (k == thr) {
#pragma unroll
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                out[wpos++] = (int32_t)(b * R + c);
        }
    }
}


// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_SEL_SM80 0
#elif 0   // SYCL: inline PTX (mma/ldmatrix/cp.async) - the XMX port is pending; see tools/fixups.py
#define STRATA_SEL_SM80 1
#else
#define STRATA_SEL_SM80 0
#endif
__dpct_inline__ uint32_t tf32_hi(float x) {
#if STRATA_SEL_SM80
    uint32_t r;
    /*
    DPCT1053: Migration of device assembly code is not supported.
    */
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return sycl::bit_cast<uint32_t>(x);
#endif
}
__dpct_inline__ void mma_tf32(float *c, const uint32_t *a, const uint32_t *b) {
#if !STRATA_SEL_SM80
    /* unreachable on SYCL: the launcher refuses this device */
#else
    /*
    DPCT1053: Migration of device assembly code is not supported.
    */
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                   "r"(b[1]));
#endif
}

/*
DPCT1110: The total declared local variable size in device function
block_scores_tc_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void block_scores_tc_kernel(
    const float *__restrict__ pooled, const float *__restrict__ q_idx,
    const int32_t *__restrict__ steps, int64_t nq, int64_t max_blocks,
    int64_t reach, float *__restrict__ out, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto sm = (float *)dpct_local;
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    auto &s_nbid =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TC_QT]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5,
              gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t)item_ct1.get_group(1) * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        sycl::float4 v = sycl::float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const sycl::float4 *>(
            q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<sycl::float4 *>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = sycl::min(lo_nbid, s_nbid[i]);
        hi_nbid = sycl::max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 =
            ((int64_t)item_ct1.get_group(2) * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier(); // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            sycl::float4 v = sycl::float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const sycl::float4 *>(
                pooled + (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<sycl::float4 *>(sK + r * TC_KS + c * 4) = v;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - sycl::bit_cast<float>(bh[0]));
            bl[1] = tf32_hi(kx1 - sycl::bit_cast<float>(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - sycl::bit_cast<float>(ah[0]));
                al[1] = tf32_hi(x1 - sycl::bit_cast<float>(ah[1]));
                al[2] = tf32_hi(x2 - sycl::bit_cast<float>(ah[2]));
                al[3] = tf32_hi(x3 - sycl::bit_cast<float>(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

#if defined(__HIPCC__)
// ---- gfx12 (RDNA4: gfx1200 / gfx1201) scorer on v_wmma_f32_16x16x16_bf16 (wave32).  Same GEMM as above: for a tile of 16
// queries, every block's score is sum over the 4 indexer heads of relu(q_h . k), K = 128.  FP32-level accuracy from a
// three-way bf16 split of both operands (x = hi + mid + lo EXACTLY - the top 8, next 8 and last 8 bits of the fp32
// mantissa, so bf16's fp32-sized exponent range needs no scaling) and the six products of order <= 2, smallest first;
// like the TF32 kernel it sums in another order than the warp kernel (not bitwise).  The tail block n_bid is the warp
// kernel's arithmetic (block_scores_tail_kernel).
//   D = A x B with A = 16 key blocks (row l%16 of a lane, k = 8*(l/16)+i), B = 16 queries (column l%16, same k):
//   a lane ends up with 8 consecutive blocks of ONE query, written as one run.  No LDS for keys: a lane reads its
//   32-byte slice of the key row from global (the 16 query tiles of a launch re-read them from L2); the queries are
//   split once per CTA into LDS.
// gfx11 (RDNA3 / RDNA3.5) has the same instruction with another fragment layout: a lane holds all 16 k of its row
// (A) or column (B) - lanes 16..31 repeat lanes 0..15 - and D[2i + l/16][l%16]; SEL_KL is the k per lane, SEL_KOFF(g)
// the first, SEL_ROW(i, g) the D row of element i.  Same products, same order per element as on gfx12.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_SEL_GFX12 1
#define STRATA_SEL_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 1
#else
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 0
#endif
#if STRATA_SEL_GFX11
constexpr int SEL_KL = 16;
#define SEL_KOFF(g) 0
#define SEL_ROW(i, g) (2 * (i) + (g))
#else
constexpr int SEL_KL = 8;
#define SEL_KOFF(g) ((g) * 8)
#define SEL_ROW(i, g) ((g) * 8 + (i))
#endif
typedef short sel_s8 __attribute__((ext_vector_type(SEL_KL)));
typedef float sel_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t sel_u4 __attribute__((ext_vector_type(SEL_KL / 2)));
constexpr int WQT = 16;                    // queries per CTA (the N of one WMMA)
constexpr int WITER = 4;                   // key tiles per warp (the CTA covers 4 warps * WITER * 16 blocks)
constexpr int WQS = IDX_DIM + 8;           // bf16 elements per LDS row: 272 bytes, conflict-free 16-byte reads

__device__ __forceinline__ sel_f8 wmma_bf16(const sel_s8& a, const sel_s8& b, const sel_f8& c) {
#if STRATA_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif STRATA_SEL_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    /* unreachable on SYCL: the launcher refuses this device */
    return c;
#endif
}
// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)
__device__ __forceinline__ void split3(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = sycl::bit_cast<uint32_t>(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);                   // exact
    mid = sycl::bit_cast<uint32_t>(r1) & 0xffff0000u;
    lo = sycl::bit_cast<uint32_t>(r1 - __uint_as_float(mid)) & 0xffff0000u;   // exact: at most 8 significant bits left
}
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t a, uint32_t b) {   // low half = a's bf16, high half = b's
#if STRATA_SEL_GFX12 || STRATA_SEL_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

__global__ void __launch_bounds__(128) block_scores_wmma_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    __shared__ __align__(16) uint16_t sq[3][IDX_HEADS][WQT][WQS];   // hi / mid / lo, [head][query][dim]
    __shared__ int s_nbid[WQT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WQT;
    for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM)[h * (IDX_DIM / 4) + c];
        const float x[4] = {v.x, v.y, v.z, v.w};
        uint32_t hb[4], mb[4], lb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) split3(x[j], hb[j], mb[j], lb[j]);
        *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) = make_uint2(pack_bf16x2(hb[0], hb[1]), pack_bf16x2(hb[2], hb[3]));
        *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) = make_uint2(pack_bf16x2(mb[0], mb[1]), pack_bf16x2(mb[2], mb[3]));
        *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) = make_uint2(pack_bf16x2(lb[0], lb[1]), pack_bf16x2(lb[2], lb[3]));
    }
    if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < WQT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t qi = q0 + l16;
    const int nb_q = s_nbid[l16];
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;          // warp-uniform; later tiles start higher
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + SEL_KOFF(g);
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept apart and added once at the end: a
        // correction summed into the big accumulator is rounded to ITS ulp at every one of the 48 steps (measured: 8e-7
        // of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float x[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL / 4; ++j) {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (rv) kv = *reinterpret_cast<const float4*>(kp + kk * 16 + 4 * j);
                x[4 * j] = kv.x; x[4 * j + 1] = kv.y; x[4 * j + 2] = kv.z; x[4 * j + 3] = kv.w;
            }
            uint32_t hb[SEL_KL], mb[SEL_KL], lb[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL; ++j) split3(x[j], hb[j], mb[j], lb[j]);
            sel_u4 ah, am, al;
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) {
                ah[j] = pack_bf16x2(hb[2 * j], hb[2 * j + 1]);
                am[j] = pack_bf16x2(mb[2 * j], mb[2 * j + 1]);
                al[j] = pack_bf16x2(lb[2 * j], lb[2 * j + 1]);
            }
            const sel_s8 Ah = __builtin_bit_cast(sel_s8, ah), Am = __builtin_bit_cast(sel_s8, am),
                         Al = __builtin_bit_cast(sel_s8, al);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8 Bh = *reinterpret_cast<const sel_s8*>(&sq[0][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bm = *reinterpret_cast<const sel_s8*>(&sq[1][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bl = *reinterpret_cast<const sel_s8*>(&sq[2][h][l16][kk * 16 + SEL_KOFF(g)]);
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane: query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// the WMMA kernel needs gfx12 (gfx1200/gfx1201) or gfx11 (gfx110x/gfx115x: the other fragment layout) code objects
bool sel_gfx12_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
                    strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)))
                      ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}
#endif  // __HIPCC__

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__dpct_inline__ void block_scores_tail_kernel(const float *__restrict__ dead,
                                              const float *__restrict__ q_idx,
                                              const int32_t *__restrict__ steps,
                                              int64_t max_blocks,
                                              float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t qi = item_ct1.get_group(2);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = item_ct1.get_local_id(2) & 31;
    const sycl::float4 k4 =
        *reinterpret_cast<const sycl::float4 *>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const sycl::float4 q4 =
            *reinterpret_cast<const sycl::float4 *>(q + h * IDX_DIM);
        float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() +
                  k4.w() * q4.w();
#pragma unroll
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        for (int o = 16; o > 0; o >>= 1) d +=
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- SYCL / XMX (Xe2: bmg-g31, lnl; sub-group 16): the block scores of many queries as one GEMM, the CUDA
// tensor-core kernel's tiling (16 queries x 16 blocks per C tile, K = 128, the four indexer heads relu'd and summed
// in head order) in joint_matrix.  A = 16 queries x 128 of one head (the indexer's queries are FP32, so they are
// staged once per work-group as FP16; rows past nq are zero), B = 16 key blocks x 128 packed for the XMX B operand,
// C = A . B^T (fp32).  Both operands are split into an FP16 hi and lo part and multiplied three ways (lo*hi, hi*lo,
// hi*hi - the CUDA TF32 kernel's order), so hi + lo's ~22 mantissa bits keep FP32-level scores: the scores and the
// selections match the warp kernel's (score max err 1e-7 of scale, 256/256 selections at 131k).
// The tail block n_bid (the `dead` key, +1e9) stays the warp kernel's arithmetic (block_scores_tail_kernel, launched
// after this).  Opt-in behind STRATA_SELECT_XMX=1 on Battlemage.
#if !defined(STRATA_NO_DG2_XMX) && !defined(STRATA_XMX_SG8_ONLY)
namespace jm = sycl::ext::oneapi::experimental::matrix;
constexpr int XQ = 16;                     // queries per work-group (one m16 tile, every head)
constexpr int XNB = 16;                    // key blocks per C tile (one XMX B tile)
constexpr int XNT = 1;                     // C tiles (x XNB blocks) per sub-group: 2 measured slower in the
                                           // engine (half the work-groups, and its reach is causal/small)
constexpr int XSG = 16;                    // XMX sub-group size
constexpr int XNSG = 8;                    // sub-groups per work-group
constexpr int XWG = XSG * XNSG;
constexpr int XSLAB = 32;                  // K per pass (the B packing's unit; a multiple of the 16 of one mad)
constexpr int XPK = XNB * 2;               // a packed row: 16 blocks x (even k, odd k) halves
constexpr int XHEADS_S = IDX_HEADS;        // the indexer heads, summed after their relu
constexpr int XQROW = XHEADS_S * IDX_DIM;  // q_idx's row stride: 4 heads x 128 (floats)
constexpr int XAROW = XHEADS_S * XSLAB;    // a staged A row: 4 heads x 32 of K (halves)

// SYCL's matrix API wants an address-space-qualified pointer: `auto` keeps address_space_cast's type
template <class T> inline auto xg(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}
template <class T> inline auto xl(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

void block_scores_xmx(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                      int64_t reach, float* out, sycl::queue& q) {
    const int64_t nqt = (nq + XQ - 1) / XQ;
    const int64_t span = (int64_t) XNB * XNT * XNSG;   // blocks one work-group covers
    const int64_t nbg = (reach + span - 1) / span;
    if (nqt <= 0 || nbg <= 0) return;
    // one slab of shared memory, carved by hand: the B packing (per sub-group), the A tile (per work-group), the C tiles
    const size_t packed_h = (size_t) XNSG * XNT * (XSLAB / 2) * XPK;
    const size_t a_h = (size_t) XQ * XAROW;
    const size_t bytes = packed_h * 4 + a_h * 4 + (size_t) XNSG * XNT * 256 * 4;   // the lo parts double each
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint8_t, 1> slm(sycl::range<1>(bytes), cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) nqt * nbg * XWG, XWG),
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(XSG)]] {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const int64_t g = (int64_t) it.get_group(0);
            const int64_t q0 = (g / nbg) * XQ;
            const int64_t b0 = (g % nbg) * span + (int64_t) sgid * (XNB * XNT);
            uint8_t* base = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::half* pk = (sycl::half*) base + (size_t) sgid * XNT * (XSLAB / 2) * XPK;
            sycl::half* pkl = (sycl::half*) (base + packed_h * 2) + (size_t) sgid * XNT * (XSLAB / 2) * XPK;
            sycl::half* sa = (sycl::half*) (base + packed_h * 4);   // the work-group's A tile (hi)
            sycl::half* sal = (sycl::half*) (base + packed_h * 4 + a_h * 2);   // and its lo part
            float* ct = (float*) (base + packed_h * 4 + a_h * 4) + (size_t) sgid * XNT * 256;
            const bool alive = b0 < reach;   // this sub-group's blocks are past every query's: skip the work
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16> acc[XHEADS_S][XNT];
#pragma unroll
            for (int h = 0; h < XHEADS_S; ++h)
#pragma unroll
                for (int t = 0; t < XNT; ++t) jm::joint_matrix_fill(sg, acc[h][t], 0.0f);
            for (int ks = 0; ks < IDX_DIM; ks += XSLAB) {
                // A: the 16 queries' 4 heads x 32 of K split into an FP16 hi and lo part (the indexer keeps FP32);
                // rows past nq zero.  hi + lo carries ~22 mantissa bits: the products below match the warp kernel
                // to FP32-level precision rather than FP16's.
                for (int i = lid; i < XQ * XAROW; i += XWG) {
                    const int r = i / XAROW, c = i - r * XAROW;
                    const int h = c / XSLAB, j = c - h * XSLAB;
                    const int64_t qi = q0 + r;
                    const float v = (qi < nq) ? q_idx[qi * XQROW + h * IDX_DIM + ks + j] : 0.0f;
                    const sycl::half hi = sycl::half(v);
                    sa[r * XAROW + c] = hi;
                    sal[r * XAROW + c] = sycl::half(v - (float) hi);
                }
                // B: the 32 blocks' 32 of K, packed for the XMX B operand: (k, n) at [(k/2) * 32 + n * 2 + (k & 1)]
                if (alive) {
                    for (int i = lane; i < XNB * XNT * XSLAB; i += XSG) {
                        const int n = i / XSLAB, k = i - n * XSLAB;
                        const int64_t b = b0 + n;
                        const float v = (b < reach) ? pooled[b * IDX_DIM + ks + k] : 0.0f;
                        const sycl::half hi = sycl::half(v);
                        const size_t o = (size_t) (n / XNB) * (size_t) (XSLAB / 2) * XPK +
                                         (size_t) (k >> 1) * XPK + (n % XNB) * 2 + (k & 1);
                        pk[o] = hi;
                        pkl[o] = sycl::half(v - (float) hi);
                    }
                }
                sycl::group_barrier(it.get_group());   // the A tile: every thread of the work-group reaches this
                if (alive) {
                    for (int kk = 0; kk < XSLAB; kk += 16) {
                        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>
                            B[XNT], Bl[XNT];
#pragma unroll
                        for (int t = 0; t < XNT; ++t) {
                            jm::joint_matrix_load(sg, B[t], xl(pk + (size_t) t * (XSLAB / 2) * XPK +
                                                                  (size_t) (kk >> 1) * XPK), (size_t) XPK);
                            jm::joint_matrix_load(sg, Bl[t], xl(pkl + (size_t) t * (XSLAB / 2) * XPK +
                                                                     (size_t) (kk >> 1) * XPK), (size_t) XPK);
                        }
#pragma unroll
                        for (int h = 0; h < XHEADS_S; ++h) {
                            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 16, 16, jm::layout::row_major>
                                A, Al;
                            jm::joint_matrix_load(sg, A, xl(sa + h * XSLAB + kk), (size_t) XAROW);
                            jm::joint_matrix_load(sg, Al, xl(sal + h * XSLAB + kk), (size_t) XAROW);
#pragma unroll
                            for (int t = 0; t < XNT; ++t) {
                                // lo*hi, hi*lo, hi*hi: the CUDA kernel's TF32 order, the smallest term first
                                jm::joint_matrix_mad(sg, acc[h][t], Al, B[t], acc[h][t]);
                                jm::joint_matrix_mad(sg, acc[h][t], A, Bl[t], acc[h][t]);
                                jm::joint_matrix_mad(sg, acc[h][t], A, B[t], acc[h][t]);
                            }
                        }
                    }
                    sycl::group_barrier(sg);   // the B packing's buffers are reused by the next slab
                }
                sycl::group_barrier(it.get_group());
            }
            if (!alive) return;
            // relu per head, heads added in head order; a lane owns one block column of each tile
            float csum[XNT][XQ];
#pragma unroll
            for (int t = 0; t < XNT; ++t)
#pragma unroll
                for (int k = 0; k < XQ; ++k) csum[t][k] = 0.0f;
#pragma unroll
            for (int h = 0; h < XHEADS_S; ++h) {
#pragma unroll
                for (int t = 0; t < XNT; ++t)
                    jm::joint_matrix_store(sg, acc[h][t], xl(ct + t * 256), (size_t) 16, jm::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int t = 0; t < XNT; ++t)
#pragma unroll
                    for (int k = 0; k < XQ; ++k) {
                        const float d = ct[t * 256 + k * 16 + lane];
                        csum[t][k] += d > 0.0f ? d : 0.0f;
                    }
                sycl::group_barrier(sg);
            }
#pragma unroll
            for (int t = 0; t < XNT; ++t) {
                const int64_t b = b0 + t * XNB + lane;   // lane == this tile's block column
                if (b >= reach || b >= max_blocks) continue;
#pragma unroll
                for (int k = 0; k < XQ; ++k) {
                    const int64_t qi = q0 + k;
                    if (qi >= nq) break;
                    // each query has its own n_bid: past it (and the tail block) is the warp kernel's
                    const int64_t nb = steps[qi * kStepCount + kStepNBid];
                    if (b < nb) out[qi * max_blocks + b] = csum[t][k];
                }
            }
        });
    });
}
#endif  // !STRATA_NO_DG2_XMX && !STRATA_XMX_SG8_ONLY

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;
#if defined(__HIPCC__)
// AMD (RDNA, wave32): a 1,024-thread block may use 192 VGPRs per lane, so the keys of 66 blocks per thread fit - contexts
// up to 4 * 1024 * 66 = 270,336 cells (the 262,144 --max-context) keep the register kernel. NVIDIA's 64 registers per
// thread at 1,024 threads allow only TK_PER.
constexpr int TK_PER_MAX = 66;
#else
constexpr int TK_PER_MAX = TK_PER;
#endif

__dpct_inline__ int block_excl_scan(int v, int *s_warp, int &total) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        /*
        DPCT1108: '__shfl_up_sync' was migrated with the experimental feature
        masked sub_group function which may not be supported by all compilers or
        runtimes. You may need to adjust the code.
        */
        const int y = dpct::experimental::shift_sub_group_right(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), x,
            o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            /*
            DPCT1108: '__shfl_up_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const int y = dpct::experimental::shift_sub_group_right(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    return r;
}

template <int PER>
/*
DPCT1110: The total declared local variable size in device function
block_topk_reg_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void block_topk_reg_kernel(const float *__restrict__ scores,
                                           const int32_t *__restrict__ steps,
                                           int64_t max_blocks, int64_t cap,
                                           int32_t *__restrict__ ids) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &hist =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TK_T / 32][256]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_warp =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[33]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_digit = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_above = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int64_t qi = item_ct1.get_group(2);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
#pragma unroll
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask))
                dpct::atomic_fetch_add<
                    sycl::access::address_space::generic_space>(
                    &hist[warp][(key[j] >> shift) & 255], w);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (t == 0) {
            int cum = above, d = 255;
#pragma unroll
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
#pragma unroll
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t)(b * R + c);
        } else if (key[j] == thr) {
#pragma unroll
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                out[wpos++] = (int32_t)(b * R + c);
        }
    }
}

#if !defined(__HIPCC__)
// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
// SCAN (STRATA_QSA_TOPK_SCAN=1, opt-in): each pass's digit search, which thread 0 ran alone over 256 bins, as one
// work-group scan and one reduce (see below); the same digit and count, so the same ids.
/*
DPCT1110: The total declared local variable size in device function
block_topk_wide_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
template <bool SCAN = false>
__dpct_inline__ void block_topk_wide_kernel(const float *__restrict__ scores,
                                            const int32_t *__restrict__ steps,
                                            int64_t max_blocks, int64_t cap,
                                            int32_t *__restrict__ ids) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &hist =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TK_T / 32][256]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_gt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TK_T / 32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_eq =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TK_T / 32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_digit = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_above = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int64_t qi = item_ct1.get_group(2);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
#pragma unroll
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t)j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                &hist[warp][(k >> shift) & 255], w);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if constexpr (SCAN) {
            // ge(t) = the cells in digits t..255. It does not grow with t, so `above + ge(t) >= width` holds for
            // t = 1..d exactly, d being the digit the serial loop below stops at (0 when it holds for none), and the
            // loop's count is above + ge(d + 1). Scan slot i holds digit 255 - i. Integers only.
            const int i = t;
            const int v = i < 256 ? hist[0][255 - i] : 0;
            const int ge = sycl::inclusive_scan_over_group(item_ct1.get_group(), v, sycl::plus<int>());   // ge(255 - i)
            const int hit = (i < 255 && (int64_t) above + ge >= width) ? 1 : 0;
            const int d = sycl::reduce_over_group(item_ct1.get_group(), hit, sycl::plus<int>());
            if (d <= 254 ? i == 254 - d : i == 0) {
                s_digit = d;
                s_above = d <= 254 ? above + ge : above;
            }
        } else
        if (t == 0) {
            int cum = above, d = 255;
#pragma unroll
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        gt += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), gt,
            o);
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        eq += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), eq,
            o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        (my_gt | my_eq) != 0
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>()) ==
            0u) continue; // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            /*
            DPCT1108: '__shfl_up_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const int y = dpct::experimental::shift_sub_group_right(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            /*
            DPCT1108: '__shfl_up_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const int y = dpct::experimental::shift_sub_group_right(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
#pragma unroll
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t)(b * R + c);
        /*
        DPCT1108: '__shfl_sync' was migrated with the experimental feature
        masked sub_group function which may not be supported by all compilers or
        runtimes. You may need to adjust the code.
        */
        run_eq += dpct::experimental::select_from_sub_group(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), pe,
            31);
        /*
        DPCT1108: '__shfl_sync' was migrated with the experimental feature
        masked sub_group function which may not be supported by all compilers or
        runtimes. You may need to adjust the code.
        */
        run_sel += dpct::experimental::select_from_sub_group(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), ps,
            31);
    }
}
#endif


// Block scores with every key block read ONCE for all of a call's queries (block_scores_kernel's grid is
// (max_blocks / 8) x nq: ~24,600 mostly-idle blocks per layer at a decode window, each key re-read per query).  A fixed
// grid strides over the blocks; per (block, query) the same arithmetic in the same order as block_scores_kernel.
// qsa_block_scores takes it for every call without an active-block count and at most MQ queries: the captured decode
// window, the uncaptured decode, and prefill's pooled16 call.
constexpr int MQ = 8;
/*
DPCT1110: The total declared local variable size in device function
block_scores_multi_kernel exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
__dpct_inline__ void block_scores_multi_kernel(
    const float *__restrict__ pooled, const float *__restrict__ dead,
    const float *__restrict__ q_idx, const int32_t *__restrict__ steps, int nq,
    int64_t max_blocks, float *__restrict__ out, bool early_exit, QsaScoreRows srow = {}) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[MQ * IDX_HEADS * IDX_DIM]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nkv =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int64_t[MQ]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nbid =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int64_t[MQ]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (!early_exit)
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < nq * IDX_HEADS * IDX_DIM;
             i += item_ct1.get_local_range(2)) qs[i] = q_idx[i];
    if (item_ct1.get_local_id(2) < nq) {
        s_nkv[item_ct1.get_local_id(2)] =
            steps[item_ct1.get_local_id(2) * kStepCount + kStepNKv];
        s_nbid[item_ct1.get_local_id(2)] =
            steps[item_ct1.get_local_id(2) * kStepCount + kStepNBid];
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    int64_t top = 0;
#pragma unroll
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        // (#783, stuchapin909) a CTA whose first block is past the batch's largest n_bid has no work: the grid is a
        // fixed 256 CTAs and a decode window reaches only a few of them, so those return before staging the queries.
        // Every thread of the CTA takes the same branch (top and blockIdx are CTA-uniform), so the barrier is safe.
        if ((int64_t)item_ct1.get_group(2) * SCORE_WARPS > top) return;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < nq * IDX_HEADS * IDX_DIM;
             i += item_ct1.get_local_range(2)) qs[i] = q_idx[i];
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    const int lane = item_ct1.get_local_id(2) & 31;
    const int64_t wstride = (int64_t)item_ct1.get_group_range(2) * SCORE_WARPS;
    for (int64_t b = (int64_t)item_ct1.get_group(2) * SCORE_WARPS +
                     (item_ct1.get_local_id(2) >> 5);
         b <= top && b < max_blocks; b += wstride) {
        // srow.n > 0: each query reads its own sequence's keys; else one set of keys for every query
        const bool own = srow.n > 0;
        const sycl::float4 kp = own ? sycl::float4{} : *reinterpret_cast<const sycl::float4 *>(
            pooled + b * IDX_DIM + lane * 4);
        const sycl::float4 kd = own ? sycl::float4{} :
            *reinterpret_cast<const sycl::float4 *>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const sycl::float4 k4 = !own ? ((b == n_bid) ? kd : kp)
                : (b == n_bid) ? *reinterpret_cast<const sycl::float4 *>(srow.dead[qi] + lane * 4)
                               : *reinterpret_cast<const sycl::float4 *>(srow.pooled[qi] + b * IDX_DIM + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sycl::float4 q4 =
                    *reinterpret_cast<const sycl::float4 *>(q + h * IDX_DIM);
                float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() +
                          k4.w() * q4.w();
#pragma unroll
                /*
                DPCT1108: '__shfl_xor_sync' was migrated with the
                experimental feature masked sub_group function which may not be
                supported by all compilers or runtimes. You may need to adjust
                the code.
                */
                for (int o = 16; o > 0; o >>= 1) d +=
                    dpct::experimental::permute_sub_group_by_xor(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), d,
                        o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// STRATA_QSA_SCORES_TRANSPOSED=1 (opt-in): block_scores_multi_kernel's early-exit form with the 4 * NQ (query, head)
// sums of a block reduced together.
template <int m, class SG>
__dpct_inline__ void scores_halve(float* v, int lane, int o, const SG& sg) {
    const bool up = (lane & o) != 0;   // this lane keeps the upper half
#pragma unroll
    for (int j = 0; j < m / 2; ++j) {
        const float send = up ? v[j] : v[j + m / 2];
        const float keep = up ? v[j + m / 2] : v[j];
        v[j] = keep + sycl::permute_group_by_xor(sg, send, o);
    }
}
template <int NQ>
__dpct_inline__ void block_scores_multi_t_kernel(const float *__restrict__ pooled, const float *__restrict__ dead,
                                                 const float *__restrict__ q_idx, const int32_t *__restrict__ steps,
                                                 int64_t max_blocks, float *__restrict__ out) {
    constexpr int C = NQ * IDX_HEADS;                                    // sums per block
    constexpr int M = C <= 4 ? 4 : (C <= 8 ? 8 : (C <= 16 ? 16 : 32));   // values per lane, a power of two
    constexpr int P = M == 4 ? 2 : (M == 8 ? 3 : (M == 16 ? 4 : 5));     // halving stages
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MQ * IDX_HEADS * IDX_DIM]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nkv = *sycl::ext::oneapi::group_local_memory_for_overwrite<int64_t[MQ]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nbid = *sycl::ext::oneapi::group_local_memory_for_overwrite<int64_t[MQ]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < (size_t) NQ) {
        s_nkv[item_ct1.get_local_id(2)] = steps[item_ct1.get_local_id(2) * kStepCount + kStepNKv];
        s_nbid[item_ct1.get_local_id(2)] = steps[item_ct1.get_local_id(2) * kStepCount + kStepNBid];
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    int64_t top = 0;
#pragma unroll
    for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t)item_ct1.get_group(2) * SCORE_WARPS > top) return;   // CTA-uniform, as in the early-exit staging
    for (int i = item_ct1.get_local_id(2); i < NQ * IDX_HEADS * IDX_DIM; i += item_ct1.get_local_range(2))
        qs[i] = q_idx[i];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int lane = item_ct1.get_local_id(2) & 31;
    const int64_t wstride = (int64_t)item_ct1.get_group_range(2) * SCORE_WARPS;
    for (int64_t b = (int64_t)item_ct1.get_group(2) * SCORE_WARPS + (item_ct1.get_local_id(2) >> 5);
         b <= top && b < max_blocks; b += wstride) {
        const sycl::float4 kp = *reinterpret_cast<const sycl::float4 *>(pooled + b * IDX_DIM + lane * 4);
        const sycl::float4 kd = *reinterpret_cast<const sycl::float4 *>(dead + lane * 4);
        float v[M];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {   // a query past its n_bid is computed and not written
            const sycl::float4 k4 = (b == s_nbid[qi]) ? kd : kp;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sycl::float4 q4 = *reinterpret_cast<const sycl::float4 *>(q + h * IDX_DIM);
                float d = k4.x() * q4.x() + k4.y() * q4.y() + k4.z() * q4.z() +
                          k4.w() * q4.w();
                v[qi * IDX_HEADS + h] = d;
            }
        }
#pragma unroll
        for (int c = C; c < M; ++c) v[c] = 0.0f;
        scores_halve<M>(v, lane, 16, sg);
        if constexpr (P >= 2) scores_halve<M / 2>(v, lane, 8, sg);
        if constexpr (P >= 3) scores_halve<M / 4>(v, lane, 4, sg);
        if constexpr (P >= 4) scores_halve<M / 8>(v, lane, 2, sg);
        if constexpr (P >= 5) scores_halve<M / 16>(v, lane, 1, sg);
        float r = v[0];
#pragma unroll
        for (int o = 16 >> P; o > 0; o >>= 1) r += sycl::permute_group_by_xor(sg, r, o);
        // lane qi < NQ gathers its query's four head sums (sum 4 qi + h sits on lane (4 qi + h) << (5 - P))
        const int qi = lane < NQ ? lane : 0;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float d = sycl::select_from_group(sg, r, (unsigned) ((qi * IDX_HEADS + h) << (5 - P)));
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane < NQ && b <= s_nbid[lane]) {
            if (b == s_nbid[lane] && s_nkv[lane] % R != 0) score += 1e9f;
            out[lane * max_blocks + b] = score;
        }
    }
}
template <int NQ>
void launch_scores_transposed(void* stream, const float* pooled, const float* dead, const float* q_idx,
                              const int32_t* steps, int64_t max_blocks, float* scores) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)->template parallel_for<qsa_scores_transposed_k<NQ>>(
        sycl::nd_range<3>(sycl::range(1, 1, 256) * sycl::range(1, 1, SCORE_WARPS * 32),
                          sycl::range(1, 1, SCORE_WARPS * 32)),
        exp_props, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            block_scores_multi_t_kernel<NQ>(pooled, dead, q_idx, steps, max_blocks, scores);
        });
}

void qwen4_decode_scores16(strata::kprof::QP queue, const float* pooled, const float* dead,
                           const float* q_idx, const int32_t* steps, int nq,
                           int64_t max_blocks, float* out) {
    constexpr int lanes = 16, blocks_per_group = 8, groups = 512;
    constexpr int threads = blocks_per_group * lanes;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4> queries(nq * IDX_HEADS * IDX_DIM / 4, h);
        h.parallel_for(sycl::nd_range<1>{groups * threads, threads},
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto sg = it.get_sub_group();
            const int lane = sg.get_local_linear_id();
            const int first = int(it.get_group_linear_id()) * blocks_per_group;
            int top = 0;
            for (int qi = 0; qi < nq; ++qi)
                top = sycl::max(top, steps[qi * kStepCount + kStepNBid]);
            if (first > top) return;
            const auto* q4 = reinterpret_cast<const sycl::float4*>(q_idx);
            for (int i = it.get_local_linear_id(); i < nq * IDX_HEADS * IDX_DIM / 4; i += threads)
                queries[i] = q4[i];
            it.barrier(sycl::access::fence_space::local_space);
            auto dot4 = [](const sycl::float4& k, const sycl::float4& q) {
                return k.x() * q.x() + k.y() * q.y() + k.z() * q.z() + k.w() * q.w();
            };
            for (int b = first + sg.get_group_linear_id(); b <= top && b < max_blocks;
                 b += groups * blocks_per_group) {
                const auto* keys = reinterpret_cast<const sycl::float4*>(pooled) + b * (IDX_DIM / 4);
                const auto* tail = reinterpret_cast<const sycl::float4*>(dead);
                const auto kl = b < top ? keys[lane] : sycl::float4{};
                const auto kh = b < top ? keys[lane + lanes] : sycl::float4{};
                for (int qi = 0; qi < nq; ++qi) {
                    const auto* step = steps + qi * kStepCount;
                    const int end = step[kStepNBid];
                    if (b > end) continue;
                    const auto low = b == end ? tail[lane] : kl;
                    const auto high = b == end ? tail[lane + lanes] : kh;
                    float score = 0.f;
#pragma unroll
                    for (int head = 0; head < IDX_HEADS; ++head) {
                        const int q = (qi * IDX_HEADS + head) * (IDX_DIM / 4) + lane;
                        // Fold the first SIMD32 butterfly step into registers.
                        float v = dot4(low, queries[q]) + dot4(high, queries[q + lanes]);
#pragma unroll
                        for (int offset = lanes / 2; offset; offset /= 2)
                            v += sycl::permute_group_by_xor(sg, v, offset);
                        score += v > 0.f ? v : 0.f;
                    }
                    if (!lane) {
                        if (b == end && step[kStepNKv] % R != 0) score += 1e9f;
                        out[int64_t(qi) * max_blocks + b] = score;
                    }
                }
            }
        });
    });
}

#if !defined(__HIPCC__)
// ---- the decode top-k on a thread-block cluster (sm_90+; S19).  One CTA per query (block_topk_reg_kernel, or
// block_topk_kernel above 33,792 blocks: a --max-context over ~135K) makes four radix passes and two scans over up to
// 65,538 blocks on ONE SM while the rest of the GPU idles - a decode window has 1-5 queries.  Here a cluster of CL_N
// CTAs shares a query: CTA r holds the keys of blocks [r * per, (r + 1) * per) in shared memory, builds the digit
// histogram of its keys, and PUSHES it into slot r of every CTA's `hin` (distributed shared memory); after one cluster
// barrier each CTA sums the CL_N slots itself, so all of them take the same digit.  The emit pass needs each CTA's
// cells above / at the threshold: pushed the same way, then each CTA offsets its own by the ranks before it.
// RTX 5070, per call at capacity = context (decode_cluster_parity --bench): 21.9 -> 15.6 us at 32K, 58 -> 18 at 128K,
// 200 -> 22 at 262K (the one-CTA kernels' digit search was serial, too: one thread over 256 bins per pass).
//
// IDENTICAL IDS, by construction rather than by luck: the threshold thr (the width-th largest key, cells counted with
// their weights) and `above` (cells with a larger key) are pure functions of the multiset of (key, weight) - integer
// histograms, summed in any order - and the digit rule is block_topk_kernel's, written as a scan (the largest digit d
// whose cells at or above it reach `need`; 0 when none). The cells emitted are then fixed: every cell of a block with
// key > thr, and the first eq_budget = width - above cells at thr in ascending order (a block at thr may be cut),
// written in ascending cell order. Position of a thread's first cell = (cells above thr before it) + min(cells at thr
// before it, eq_budget): the telescoped sum of the reference's per-thread clamp. NaN keys are 0 (order_key) as there.
//
// Barriers: barrier.cluster arrive / wait (each CTA's threads all take part; it also orders the CTA's own shared
// memory, so it doubles as __syncthreads). Phase 0 is a relaxed arrive at entry, waited before the first remote store
// (a CTA's shared memory exists once it runs). Pushes go out before the arrive that releases them, and nothing reads
// another CTA's memory after the last wait - so a CTA may exit without a closing barrier (a wait counts the threads
// that have not exited). `hin` alternates by pass parity: CTA x reads slot buffer p&1 in pass p before arriving at
// pass p+1's barrier, and nobody writes buffer p&1 again (pass p+2) before waiting on that barrier.
constexpr int CL_N = 8;        // CTAs per query (the portable cluster size)
constexpr int CL_T = 1024;     // threads per CTA
constexpr int CL_MAXQ = 16;    // larger calls (prefill sub-batches) fill the GPU with one CTA per query already
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 900
#define STRATA_SEL_CLUSTER 1
#else
#define STRATA_SEL_CLUSTER 0   // an older target's code is a trap; qsa_block_topk_cluster never launches it there
#endif

#if STRATA_SEL_CLUSTER
__dpct_inline__ void cl_arrive_relaxed() {
    /*
    DPCT1053: Migration of device assembly code is not supported.
    */
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
/*
DPCT1053: Migration of device assembly code is not supported.
*/
__dpct_inline__ void cl_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" :: : "memory");
}
/*
DPCT1053: Migration of device assembly code is not supported.
*/
__dpct_inline__ void cl_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" :: : "memory");
}
__dpct_inline__ unsigned cl_rank() {
    unsigned r;
    /*
    DPCT1053: Migration of device assembly code is not supported.
    */
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename T>
__dpct_inline__ T *cl_map(T *p,
                          unsigned rank) { // p in CTA `rank`'s shared memory
    uint64_t o;
    /*
    DPCT1053: Migration of device assembly code is not supported.
    */
    asm volatile("mapa.u64 %0, %1, %2;\n"
                 : "=l"(o)
                 : "l"((uint64_t)p), "r"(rank));
    return reinterpret_cast<T*>(o);
}
// exclusive block scan of a 64-bit value over CL_T threads; `total` = the CTA's sum
__dpct_inline__ unsigned long long cl_excl_scan64(unsigned long long v,
                                                  unsigned long long *s_warp,
                                                  unsigned long long &total) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        /*
        DPCT1108: '__shfl_up_sync' was migrated with the experimental feature
        masked sub_group function which may not be supported by all compilers or
        runtimes. You may need to adjust the code.
        */
        const unsigned long long y = dpct::experimental::shift_sub_group_right(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), x,
            o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            /*
            DPCT1108: '__shfl_up_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const unsigned long long y =
                dpct::experimental::shift_sub_group_right(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    total = s_warp[32];
    return s_warp[warp] + x - v;
}
#endif

// grid (CL_N, nq), cluster (CL_N, 1, 1), CL_T threads, dynamic shared memory: ceil(max_blocks / CL_N) keys
/*
DPCT1110: The total declared local variable size in device function
block_topk_cluster_kernel exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
void block_topk_cluster_kernel(const float *__restrict__ scores,
                               const int32_t *__restrict__ steps,
                               int64_t max_blocks, int64_t cap,
                               int32_t *__restrict__ ids, uint8_t *dpct_local) {
#if STRATA_SEL_CLUSTER
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto keys = (uint32_t *)dpct_local; // this CTA's blocks' keys
    auto &hin =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[2][CL_N][256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<
                3>()); // the cluster's histograms, slot = the pushing rank
    auto &hloc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[2][256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<
                3>()); // this CTA's histogram
    auto &cnt = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[CL_N]>(
        sycl::ext::oneapi::this_work_item::get_work_group<
            3>()); // per rank: its cells above thr (low 32 bits) and at it
                   // (high)
    auto &s_warp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[33]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_prefix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_above = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const unsigned rank = cl_rank();
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    cl_arrive_relaxed();                                // phase 0: this CTA runs
    const int64_t qi = item_ct1.get_group(1);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {                                // the identity, split over the cluster; no remote access
#pragma unroll
        for (int64_t j = (int64_t)rank * CL_T + t; j < n_kv;
             j += (int64_t)CL_N * CL_T) out[j] = (int32_t)j;
        return;
    }
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;       // <= ceil(max_blocks / CL_N), the keys the host sized
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    const float* sc = scores + qi * max_blocks + lo;
#pragma unroll
    for (int i = t; i < n; i += CL_T) keys[i] = order_key(sc[i]);
#pragma unroll
    for (int i = t; i < 2 * 256; i += CL_T)(&hloc[0][0])[i] = 0;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    uint32_t prefix = 0;
    int above = 0;                                      // cells strictly above the digits fixed so far
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = hloc[pass & 1];
        // warp-aggregated: the scores share their top bits, so plain atomics would queue on a few bins
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            int bin = -1;
            if (i < n) {
                const uint32_t k = keys[i];
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
            }
            const unsigned same = dpct::match_any_over_sub_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(), 0xffffffffu,
                bin);
            if (bin >= 0 && lane == dpct::ffs<int>(same) - 1)
                dpct::atomic_fetch_add<
                    sycl::access::address_space::generic_space>(
                    &hl[bin], sycl::popcount(same) * R);
            if (bin >= 0 && i == tail_i) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&hl[bin],
                                                            wtail - R);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (pass == 0) cl_wait();                       // phase 0 done: every CTA's shared memory is there
        for (int i = t; i < CL_N * 64; i += CL_T) {     // the histogram into slot `rank` of every CTA, as int4
            const int dst = i >> 6, c = i & 63;
            *cl_map(reinterpret_cast<sycl::int4 *>(&hin[pass & 1][rank][0]) + c,
                    (unsigned)dst) =
                reinterpret_cast<const sycl::int4 *>(hl)[c];
        }
#pragma unroll
        for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
        cl_arrive();
        cl_wait();
        if (warp == 0) {
            // lane L owns digits 255 - 8L down to 248 - 8L; the digit holding the need-th cell from the top
            const int need = (int) width - above;
            int tot[8], part = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = 255 - 8 * lane - k;
                int v = 0;
#pragma unroll
                for (int r = 0; r < CL_N; ++r) v += hin[pass & 1][r][d];
                tot[k] = v;
                part += v;
            }
            int incl = part;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                /*
                DPCT1108: '__shfl_up_sync' was migrated with the experimental
                feature masked sub_group function which may not be supported by
                all compilers or runtimes. You may need to adjust the code.
                */
                const int y = dpct::experimental::shift_sub_group_right(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), incl,
                    o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - part;
            const unsigned hit = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        excl < need && incl >= need
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
            // no hit cannot happen (the cells total n_kv > width); the reference would then take digit 0
            const int who = hit ? dpct::ffs<int>(hit) - 1 : 31;
            if (lane == who) {
                int acc = excl, k = 0;
#pragma unroll
                for (; k < 7; ++k) {
                    if (acc + tot[k] >= need) break;
                    acc += tot[k];
                }
                s_prefix = prefix | ((uint32_t) (255 - 8 * lane - k) << shift);
                s_above = above + acc;
            }
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        prefix = s_prefix;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells at thr that fit, lowest index first
    // each thread a contiguous run of the CTA's keys; an odd run length keeps the shared reads conflict-free
    int seg = (n + CL_T - 1) / CL_T;
    if ((seg & 1) == 0 && seg > 0) ++seg;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i], w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) *cl_map(&cnt[rank], (unsigned) t) = cta;
    cl_arrive();
    cl_wait();
    int64_t gt_off = 0, eq_off = 0;
#pragma unroll
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i];
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if (k > thr) {
#pragma unroll
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t)(b * R + c);
        } else if (k == thr) {
#pragma unroll
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                out[wpos++] = (int32_t)(b * R + c);
        }
    }
#else
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    /* unreachable on SYCL: the launcher refuses this device */
#endif
}
#endif  // !__HIPCC__

// the opt-in decode switches (default off), read once, one log line when on
bool scores_transposed_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_SCORES_TRANSPOSED");
        const bool o = v != nullptr && v[0] == '1';
        if (o) std::fprintf(stderr, "strata: STRATA_QSA_SCORES_TRANSPOSED=1 (decode QSA block scores: a block's "
                                    "(query, head) sums reduced together; the same scores)\n");
        return o;
    }();
    return on;
}
bool topk_scan_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_TOPK_SCAN");
        const bool o = v != nullptr && v[0] == '1';
        if (o) std::fprintf(stderr, "strata: STRATA_QSA_TOPK_SCAN=1 (wide QSA top-k: the digit search as a "
                                    "work-group scan; the same ids)\n");
        return o;
    }();
    return on;
}
}  // namespace

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    const QsaScoreRows srow = rows;
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
        auto early_ct7 = early;
        cgh.parallel_for<dpct_kernel_name<class block_scores_rows_kernel_a3>>(
            sycl::nd_range<3>(sycl::range(1, 1, 256) * sycl::range(1, 1, SCORE_WARPS * 32),
                              sycl::range(1, 1, SCORE_WARPS * 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                block_scores_multi_kernel(nullptr, nullptr, q_idx, steps, (int)nq, max_blocks, scores, early_ct7, srow);
            });
    });
}

// SYCL port: the prompt path's block scores as oneMKL GEMM tiles (prefill.cpp): S[q * IDX_HEADS + h][b - b0] is
// pooled[b] . q_idx[q][h] for the blocks [b0, b0 + nb); this turns them into scores[q][b] - relu per indexer head,
// summed in head order - and gives block n_bid the dead key with block_scores_kernel's +1e9 rule. Blocks past a
// query's n_bid are not written, as in qsa_block_scores. FP32, another summation order than the warp kernel: not
// bitwise (relative error 2-4e-7; the same selection but for near-ties).
void qsa_block_scores_reduce(const float* S, int64_t ld, int64_t b0, int64_t nb, const float* dead, const float* q_idx,
                             const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores, void* stream) {
    if (nq <= 0 || nb <= 0) return;
    strata::q_of(stream)->parallel_for(sycl::range<2>((size_t) nq, (size_t) nb), [=](sycl::id<2> it) {
        const int64_t qi = (int64_t) it[0], b = b0 + (int64_t) it[1];
        const int64_t n_kv = steps[qi * kStepCount + kStepNKv], n_bid = steps[qi * kStepCount + kStepNBid];
        if (b > n_bid || b >= max_blocks) return;
        float score = 0.0f;
        if (b == n_bid) {
            for (int h = 0; h < IDX_HEADS; ++h) {
                float d = 0.0f;
                for (int i = 0; i < IDX_DIM; ++i) d += dead[i] * q_idx[(qi * IDX_HEADS + h) * IDX_DIM + i];
                score += d > 0.0f ? d : 0.0f;
            }
            if (n_kv % R != 0) score += 1e9f;
        } else {
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = S[(size_t) (qi * IDX_HEADS + h) * (size_t) ld + (size_t) (b - b0)];
                score += d > 0.0f ? d : 0.0f;
            }
        }
        scores[(size_t) qi * (size_t) max_blocks + (size_t) b] = score;
    });
}

// Share a pooled key across four queries. SIMD16 first folds the two
// halves of the original SIMD32 dot, then keeps the same XOR tree.
static void qwen4_prompt_scores(const float* pooled, const float* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t max_blocks,
                                int64_t reach, float* out, strata::kprof::QP queue) {
    constexpr int Queries = 4, Lanes = 16, Subgroups = 8, Threads = Lanes * Subgroups;
    queue->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((nq + Queries - 1) / Queries,
                                      ((reach + Subgroups - 1) / Subgroups) * Threads),
                          sycl::range<2>(1, Threads)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(Lanes)]] {
            const int lane = item.get_local_id(1) % Lanes;
            const int block = item.get_group(1) * Subgroups + item.get_local_id(1) / Lanes;
            if (block >= reach) return;
            const auto subgroup = item.get_sub_group();
            const int64_t first = item.get_group(0) * Queries;
            int last_block = -1;
#pragma unroll
            for (int offset = 0; offset < Queries; ++offset) {
                const int64_t qi = first + offset;
                if (qi < nq) last_block = sycl::max(last_block, steps[qi * kStepCount + kStepNBid]);
            }
            if (block > last_block) return;
            sycl::float4 key_lo{}, key_hi{};
            if (block < last_block) {
                const auto* key = reinterpret_cast<const sycl::float4*>(pooled + block * IDX_DIM);
                key_lo = key[lane];
                key_hi = key[lane + Lanes];
            }
            auto dot4 = [](const sycl::float4& k, const sycl::float4& q) {
                return k.x() * q.x() + k.y() * q.y() + k.z() * q.z() + k.w() * q.w();
            };
#pragma unroll
            for (int offset = 0; offset < Queries; ++offset) {
                const int64_t qi = first + offset;
                if (qi >= nq) break;
                const auto* st = steps + qi * kStepCount;
                const bool tail = block == st[kStepNBid];
                if (block > st[kStepNBid]) continue;
                const auto* dead_key = reinterpret_cast<const sycl::float4*>(dead);
                const auto lo = tail ? dead_key[lane] : key_lo;
                const auto hi = tail ? dead_key[lane + Lanes] : key_hi;
                const auto* query = reinterpret_cast<const sycl::float4*>(q_idx + qi * IDX_HEADS * IDX_DIM);
                float score = 0.0f;
#pragma unroll
                for (int head = 0; head < IDX_HEADS; ++head) {
                    const auto* q = query + head * (IDX_DIM / 4);
                    float d = dot4(lo, q[lane]) + dot4(hi, q[lane + Lanes]);
#pragma unroll
                    for (int other = Lanes / 2; other > 0; other >>= 1)
                        d += sycl::permute_group_by_xor(subgroup, d, other);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (tail && st[kStepNKv] % R != 0) score += 1e9f;
                    out[qi * max_blocks + block] = score;
                }
            }
        });
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    static const bool multi = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    if (multi && nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        const bool scores16 = qwen4_bmg::qsa();
        if (scores16 && max_blocks > 4096 && qwen4_bmg::verify(strata::q_of(stream)->get_device())) {
            qwen4_decode_scores16(strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__),
                                  pooled, dead, q_idx, steps, int(nq), max_blocks, scores);
            return;
        }
        // STRATA_QSA_EARLY_EXIT=0 keeps the old staging (every CTA loads the queries first); the scores are the same bits
        static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
        if (scores_transposed_on() && early) {   // opt-in: block_scores_multi_t_kernel, the same scores
            switch (nq) {
                case 1: launch_scores_transposed<1>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                case 2: launch_scores_transposed<2>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                case 3: launch_scores_transposed<3>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                case 4: launch_scores_transposed<4>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                case 5: launch_scores_transposed<5>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                case 6: launch_scores_transposed<6>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                case 7: launch_scores_transposed<7>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
                default: launch_scores_transposed<8>(stream, pooled, dead, q_idx, steps, max_blocks, scores); break;
            }
            return;
        }
        {
            strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
                ->submit([&](sycl::handler &cgh) {
                    auto early_ct7 = early;

                    cgh.parallel_for<dpct_kernel_name<
                        class block_scores_multi_kernel_dea7d4>>(
                        sycl::nd_range<3>(
                            sycl::range(1, 1, 256) *
                                sycl::range(1, 1, SCORE_WARPS * 32),
                            sycl::range(1, 1, SCORE_WARPS * 32)),
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                block_scores_multi_kernel(
                                    pooled, dead, q_idx, steps, (int)nq,
                                    max_blocks, scores, early_ct7);
                            });
                });
        }
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use
        the error codes. The cudaGetLastError function call was replaced with 0.
        You need to rewrite this code.
        */
        const dpct::err0 e = 0;
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */

        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // Qwen4 prompt selection reads batches of up to 256 queries. Use the
    // measured range around the transition from identity to sparse selection.
    if (active_blocks > 0 && nq >= 128 && nq <= 256 && reach >= 576 && reach <= 1025 &&
        qwen4_bmg::qsa() && qwen4_bmg::verify(strata::q_of(stream)->get_device())) {
        qwen4_prompt_scores(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores,
                            strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__));
        return;
    }
    const dpct::dim3 grid((unsigned)((reach + SCORE_WARPS - 1) / SCORE_WARPS),
                          (unsigned)nq);
    {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class block_scores_kernel_925c9d>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, SCORE_WARPS * 32),
                                  sycl::range(1, 1, SCORE_WARPS * 32)),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        block_scores_kernel(pooled, dead, q_idx, steps,
                                            max_blocks, scores);
                    });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}

bool qsa_block_scores_tc(const float *pooled, const float *dead,
                         const float *q_idx, const int32_t *steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes &s, float *scores,
                         void *stream, int64_t active_blocks) try {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
#if defined(__HIPCC__)
    // AMD: the gfx12 (RDNA4) WMMA scorer, opt-in (STRATA_SELECT_WMMA=1): it selects slightly differently from the warp
    // kernel (254/256 queries the same), so the default keeps the warp kernel; every other target keeps it too (false)
    static const bool wmma_on = [] {
        const char* v = std::getenv("STRATA_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (!wmma_on || !sel_gfx12_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t per = (int64_t) 4 * WITER * 16;
        const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
        block_scores_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#else
    {   // sm_80 or newer (TF32 MMA); an older card keeps the warp kernel
        static int cc_major[64] = {};
        int dev = 0;
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
        if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 ||
            dev < 0 || dev >= 64) {
            ; return false;
        }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (DPCT_CHECK_ERROR(
                    major = dpct::get_device(dev).get_major_version()) != 0) {
                /*
                DPCT1026: The call to cudaGetLastError was removed because
                this functionality is redundant in SYCL.
                */
                return false;
            }
            // STRATA_QSA_WARP=1|select (an A/B arm): the pre-sm_80 kernels on any card, as RTX 20 runs them
            const char* w = std::getenv("STRATA_QSA_WARP");
            cc_major[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : strata::cc_major_of(major);
        }
        (void) cc_major[dev];
#if !defined(STRATA_NO_DG2_XMX) && !defined(STRATA_XMX_SG8_ONLY)
        static const bool xmx_on = [] {
            const char* v = std::getenv("STRATA_SELECT_XMX");
            return v != nullptr && v[0] == '1';
        }();
        static const bool warp_only = [] {
            const char* v = std::getenv("STRATA_QSA_WARP");
            return v != nullptr && (v[0] == '1' || !std::strcmp(v, "select"));
        }();
        sycl::queue* q = strata::q_of(stream);
        if (xmx_on && !warp_only && strata::intel_gpu_gen(q->get_device()) == strata::IntelGpuGen::Battlemage) {
            const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
            block_scores_xmx(pooled, q_idx, steps, nq, max_blocks, reach, scores, *q);
            q->parallel_for<class qsa_scores_tail_sycl>(
                sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t) nq) * sycl::range<3>(1, 1, 32),
                                  sycl::range<3>(1, 1, 32)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    block_scores_tail_kernel(dead, q_idx, steps, max_blocks, scores);
                });
            return true;
        }
#endif
        return false;   // default / STRATA_SELECT_XMX!=1 / non-Battlemage: the caller takes the warp kernel
    }
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    int adev = 0;
    adev = dpct::get_current_device_id();
    /*
    DPCT1083: The size of local memory in the migrated code may be different
    from the original code. Check that the allocated memory size in the migrated
    code is correct.
    */
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int)sizeof(float);
    if (!attr[adev]) {
        /*
        DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
        because SYCL currently does not support corresponding setting.
        */
        if (0 != 0) {
            /*
            DPCT1026: The call to cudaGetLastError was removed because this
            functionality is redundant in SYCL.
            */
            return false;
        }
        attr[adev] = true;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dpct::dim3 grid((unsigned)((reach + per - 1) / per),
                          (unsigned)((nq + TC_QT - 1) / TC_QT));
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(bytes), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class block_scores_tc_kernel_bc5f07>>(
                    sycl::nd_range<3>(grid * sycl::range(1, 1, 128),
                                      sycl::range(1, 1, 128)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        block_scores_tc_kernel(
                            pooled, q_idx, steps, nq, max_blocks, reach, scores,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<
                dpct_kernel_name<class block_scores_tail_kernel_70dfaa>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)nq) *
                                      sycl::range(1, 1, 32),
                                  sycl::range(1, 1, 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        block_scores_tail_kernel(dead, q_idx, steps, max_blocks,
                                                 scores);
                    });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */

    return true;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class block_topk_kernel_213104>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)nq) *
                                      sycl::range(1, 1, TOPK_T),
                                  sycl::range(1, 1, TOPK_T)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    block_topk_kernel(scores, steps, max_blocks, cap, ids);
                });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}

#if !defined(__HIPCC__)
// Only Turing has a retained model measurement for this CUDA dispatch. Other CUDA devices keep the capacity rule
// (the RTX 5070 regression below). Cache the properties per calling thread; layer-split device switches are checked.
static bool topk_active_turing_device() try {
    int dev = 0;
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) !=
        0) return false;
    static thread_local int cached_device = -1;
    static thread_local bool turing = false;
    if (dev != cached_device) {
        dpct::device_info prop{};
        if (DPCT_CHECK_ERROR(dpct::get_device(dev).get_device_info(prop)) !=
            0) return false;
        /*
        DPCT1005: The SYCL device version is different from CUDA Compute
        Compatibility. You may need to rewrite this code.
        */
        turing = prop.get_major_version() == 7 && prop.get_minor_version() == 5;
        cached_device = dev;
    }
    return turing;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
#endif

bool qsa_block_topk_cluster(const float *scores, const int32_t *steps,
                            int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes &s, int32_t *ids,
                            void *stream) try {
#if 1   // SYCL port: no thread-block clusters (sm_90): the caller takes the plain top-k
    (void) scores; (void) steps; (void) nq; (void) max_blocks; (void) cap; (void) s; (void) ids; (void) stream;
    return false;
#else
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const size_t smem = (size_t) ((max_blocks + CL_N - 1) / CL_N) * sizeof(uint32_t);
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs sm_90+ (the
    // card's, or STRATA_EMULATE_CC's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which. `opt`: the dynamic shared memory opted in.
    static int ok[64] = {};
    static size_t opt[64] = {};
    int dev = 0;
    /*
    DPCT1026: The call to cudaGetLastError was removed because this
    functionality is redundant in SYCL.
    */
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 || dev < 0 ||
        dev >= 64) {
        ; return false;
    }
    if (ok[dev] == 0) {
        int major = 0;
        dpct::kernel_function_info fa{};
        const bool code =
            DPCT_CHECK_ERROR(
                major = dpct::get_device(dev).get_major_version()) == 0 &&
            strata::cc_major_of(major) >= 9 &&
            DPCT_CHECK_ERROR(dpct::get_kernel_function_info(
                &fa, (const void *)block_topk_cluster_kernel)) == 0 &&
            fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
        ok[dev] = code ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    if (smem > opt[dev]) {   // a larger capacity: opt in, and check that a cluster of CL_N such CTAs can be resident
        int clusters = 0;
        cudaLaunchConfig_t q{};
        cudaLaunchAttribute qa[1];
        qa[0].id = cudaLaunchAttributeClusterDimension;
        qa[0].val.clusterDim.x = CL_N;
        qa[0].val.clusterDim.y = 1;
        qa[0].val.clusterDim.z = 1;
        q.gridDim = dpct::dim3(CL_N, 1, 1);
        q.blockDim = dpct::dim3(CL_T, 1, 1);
        q.dynamicSmemBytes = smem;
        q.attrs = qa;
        q.numAttrs = 1;
        /*
        DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
        because SYCL currently does not support corresponding setting.
        */
        if (0 != 0 ||
            /*
            DPCT1007: Migration of cudaOccupancyMaxActiveClusters is not
            supported.
            */
            cudaOccupancyMaxActiveClusters(&clusters, block_topk_cluster_kernel,
                                           &q) != 0 ||
            clusters < 1) {
            /*
            DPCT1026: The call to cudaGetLastError was removed because this
            functionality is redundant in SYCL.
            */
            return false; // this capacity takes the one-CTA kernels; a smaller
                          // one may still fit
        }
        opt[dev] = smem;
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dpct::dim3(CL_N, (unsigned)nq, 1);
    cfg.blockDim = dpct::dim3(CL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = strata::q_of(stream);
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const dpct::err0 e = cudaLaunchKernelEx(
        &cfg, block_topk_cluster_kernel, scores, steps, max_blocks, cap, ids);
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */

    return true;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#ifdef STRATA_Q4S_BMG_AOT
namespace q4s_select_detail {
// Keep the first pair of the SIMD32 reduction in one lane. A work-group
// reuses each pooled key across the active verification rows.
#ifdef STRATA_Q4_LITE
template<int Rows>
#endif
void qwen4_decode_scores16(strata::kprof::QP queue, const float* pooled, const float* dead,
#ifdef STRATA_Q4_LITE
                           const float* q_idx, const int32_t* steps, int count,
#else
                           const float* q_idx, const int32_t* steps, int nq,
#endif
                           int64_t max_blocks, float* out) {
#ifdef STRATA_Q4_LITE
    constexpr bool Direct = Rows != 0;
    const int nq = Direct ? Rows : count;
    constexpr int lanes = 16, blocks_per_group = 8;
    const int groups = Direct ? int((max_blocks + blocks_per_group - 1) / blocks_per_group) : 512;
#else
    constexpr int lanes = 16, blocks_per_group = 8, groups = 512;
#endif
    constexpr int threads = blocks_per_group * lanes;
    queue.submit([&](sycl::handler& h) {
#ifdef STRATA_Q4_LITE
        sycl::local_accessor<sycl::float4> queries(Direct ? 1 : nq * IDX_HEADS * IDX_DIM / 4, h);
        h.parallel_for(sycl::nd_range<1>{size_t(groups) * threads, threads},
#else
        sycl::local_accessor<sycl::float4> queries(nq * IDX_HEADS * IDX_DIM / 4, h);
        h.parallel_for(sycl::nd_range<1>{groups * threads, threads},
#endif
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
#ifdef STRATA_Q4_LITE
            const int queries_count = Direct ? Rows : count;
#endif
            const auto sg = it.get_sub_group();
            const int lane = sg.get_local_linear_id();
            const int first = int(it.get_group_linear_id()) * blocks_per_group;
#ifdef STRATA_Q4_LITE
            int top = 0, bottom = int(max_blocks);
            for (int qi = 0; qi < queries_count; ++qi) {
                const int end = steps[qi * kStepCount + kStepNBid];
                top = sycl::max(top, end);
                if constexpr (Direct) bottom = sycl::min(bottom, end);
            }
#else
            int top = 0;
            for (int qi = 0; qi < nq; ++qi)
                top = sycl::max(top, steps[qi * kStepCount + kStepNBid]);
#endif
            if (first > top) return;
            const auto* q4 = reinterpret_cast<const sycl::float4*>(q_idx);
#ifdef STRATA_Q4_LITE
            // With at most eight rows the queries fit in cache. Load them directly
            // to avoid a local copy and a work-group barrier for each eight keys.
            if constexpr (!Direct) {
                for (int i = it.get_local_linear_id(); i < nq * IDX_HEADS * IDX_DIM / 4; i += threads)
                    queries[i] = q4[i];
                it.barrier(sycl::access::fence_space::local_space);
            }
            const auto query = [&](int i) {
                if constexpr (Direct) return q4[i];
                else return queries[i];
            };
#else
            for (int i = it.get_local_linear_id(); i < nq * IDX_HEADS * IDX_DIM / 4; i += threads)
                queries[i] = q4[i];
            it.barrier(sycl::access::fence_space::local_space);
#endif
            auto dot4 = [](const sycl::float4& k, const sycl::float4& q) {
                return k.x() * q.x() + k.y() * q.y() + k.z() * q.z() + k.w() * q.w();
            };
#ifdef STRATA_Q4_LITE
            const int block = first + sg.get_group_linear_id();
            if (Direct && block < bottom) {
                // Each of the four index heads uses the original butterfly.
                // After each of its first two steps the upper lanes carry
                // another head, so the last two steps are shared.
                static_assert(IDX_HEADS == 4 && lanes == 16);
                const auto* keys = reinterpret_cast<const sycl::float4*>(pooled) + block * (IDX_DIM / 4);
                const auto low = keys[lane], high = keys[lane + lanes];
#pragma unroll
                for (int qi = 0; qi < queries_count; ++qi) {
                    float dots[IDX_HEADS];
#pragma unroll
                    for (int head = 0; head < IDX_HEADS; ++head) {
                        const int q = (qi * IDX_HEADS + head) * (IDX_DIM / 4) + lane;
                        dots[head] = dot4(low, q4[q]) + dot4(high, q4[q + lanes]);
                    }
#pragma unroll
                    for (int span = 2; span; span /= 2) {
                        const int bit = span * 4;
                        const bool upper = lane & bit;
#pragma unroll
                        for (int j = 0; j < span; ++j) {
                            const float x = dots[j], y = dots[j + span];
                            const float other = sycl::permute_group_by_xor(sg, upper ? x : y, bit);
                            dots[j] = (upper ? y : x) + other;
                        }
                    }
#pragma unroll
                    for (int offset = 2; offset; offset /= 2)
                        dots[0] += sycl::permute_group_by_xor(sg, dots[0], offset);
                    float score = 0.f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float v = sycl::group_broadcast(sg, dots[0], 4 * h);
                        score += v > 0.f ? v : 0.f;
                    }
                    if (!lane) out[int64_t(qi) * max_blocks + block] = score;
                }
                return;
            }
            auto evaluate = [&](int qi, sycl::float4 low, sycl::float4 high) {
                float score = 0.f;
#pragma unroll
                for (int head = 0; head < IDX_HEADS; ++head) {
                    const int q = (qi * IDX_HEADS + head) * (IDX_DIM / 4) + lane;
                    // Fold the first SIMD32 butterfly step into registers.
                    float v = dot4(low, query(q)) + dot4(high, query(q + lanes));
#pragma unroll
                    for (int offset = lanes / 2; offset; offset /= 2)
                        v += sycl::permute_group_by_xor(sg, v, offset);
                    score += v > 0.f ? v : 0.f;
                }
                return score;
            };
            constexpr int stride = 512 * blocks_per_group;
            for (int b = block; b <= top && b < max_blocks; b += stride) {
#else
            for (int b = first + sg.get_group_linear_id(); b <= top && b < max_blocks;
                 b += groups * blocks_per_group) {
#endif
                const auto* keys = reinterpret_cast<const sycl::float4*>(pooled) + b * (IDX_DIM / 4);
                const auto* tail = reinterpret_cast<const sycl::float4*>(dead);
                const auto kl = b < top ? keys[lane] : sycl::float4{};
                const auto kh = b < top ? keys[lane + lanes] : sycl::float4{};
#ifdef STRATA_Q4_LITE
#pragma unroll (Direct ? 8 : 1)
                for (int qi = 0; qi < queries_count; ++qi) {
#else
                for (int qi = 0; qi < nq; ++qi) {
#endif
                    const auto* step = steps + qi * kStepCount;
                    const int end = step[kStepNBid];
                    if (b > end) continue;
#ifdef STRATA_Q4_LITE
                    const float score = evaluate(qi, b == end ? tail[lane] : kl,
                                                      b == end ? tail[lane + lanes] : kh);
                    if (!lane) out[int64_t(qi) * max_blocks + b] =
                        b == end && step[kStepNKv] % R != 0 ? score + 1e9f : score;
#else
                    const auto low = b == end ? tail[lane] : kl;
                    const auto high = b == end ? tail[lane + lanes] : kh;
                    float score = 0.f;
#pragma unroll
                    for (int head = 0; head < IDX_HEADS; ++head) {
                        const int q = (qi * IDX_HEADS + head) * (IDX_DIM / 4) + lane;
                        // Fold the first SIMD32 butterfly step into registers.
                        float v = dot4(low, queries[q]) + dot4(high, queries[q + lanes]);
#pragma unroll
                        for (int offset = lanes / 2; offset; offset /= 2)
                            v += sycl::permute_group_by_xor(sg, v, offset);
                        score += v > 0.f ? v : 0.f;
                    }
                    if (!lane) {
                        if (b == end && step[kStepNKv] % R != 0) score += 1e9f;
                        out[int64_t(qi) * max_blocks + b] = score;
                    }
#endif
                }
#ifdef STRATA_Q4_LITE
                // A direct launch already covers every column once.
                if constexpr (Direct) break;
#endif
            }
        });
    });
}
static void qwen4_prompt_scores(const float* pooled, const float* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t max_blocks,
                                int64_t reach, float* out, strata::kprof::QP queue) {
    constexpr int Queries = 4, Lanes = 16, Subgroups = 8, Threads = Lanes * Subgroups;
    queue->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((nq + Queries - 1) / Queries,
                                      ((reach + Subgroups - 1) / Subgroups) * Threads),
                          sycl::range<2>(1, Threads)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(Lanes)]] {
            const int lane = item.get_local_id(1) % Lanes;
            const int block = item.get_group(1) * Subgroups + item.get_local_id(1) / Lanes;
            if (block >= reach) return;
            const auto subgroup = item.get_sub_group();
            const int64_t first = item.get_group(0) * Queries;
            int last_block = -1;
#pragma unroll
            for (int offset = 0; offset < Queries; ++offset) {
                const int64_t qi = first + offset;
                if (qi < nq) last_block = sycl::max(last_block, steps[qi * kStepCount + kStepNBid]);
            }
            if (block > last_block) return;
            sycl::float4 key_lo{}, key_hi{};
            if (block < last_block) {
                const auto* key = reinterpret_cast<const sycl::float4*>(pooled + block * IDX_DIM);
                key_lo = key[lane];
                key_hi = key[lane + Lanes];
            }
            auto dot4 = [](const sycl::float4& k, const sycl::float4& q) {
                return k.x() * q.x() + k.y() * q.y() + k.z() * q.z() + k.w() * q.w();
            };
#pragma unroll
            for (int offset = 0; offset < Queries; ++offset) {
                const int64_t qi = first + offset;
                if (qi >= nq) break;
                const auto* st = steps + qi * kStepCount;
                const bool tail = block == st[kStepNBid];
                if (block > st[kStepNBid]) continue;
                const auto* dead_key = reinterpret_cast<const sycl::float4*>(dead);
                const auto lo = tail ? dead_key[lane] : key_lo;
                const auto hi = tail ? dead_key[lane + Lanes] : key_hi;
                const auto* query = reinterpret_cast<const sycl::float4*>(q_idx + qi * IDX_HEADS * IDX_DIM);
                float score = 0.0f;
#pragma unroll
                for (int head = 0; head < IDX_HEADS; ++head) {
                    const auto* q = query + head * (IDX_DIM / 4);
                    float d = dot4(lo, q[lane]) + dot4(hi, q[lane + Lanes]);
#pragma unroll
                    for (int other = Lanes / 2; other > 0; other >>= 1)
                        d += sycl::permute_group_by_xor(subgroup, d, other);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (tail && st[kStepNKv] % R != 0) score += 1e9f;
                    out[qi * max_blocks + block] = score;
                }
            }
        });
}
#ifdef STRATA_Q4_LITE
// One B70 work-group covers a query in 32 subgroups. Count live cells
// rather than blocks. Scan the subgroup totals after one barrier. The final
// stable scatter uses all 32 even when the histogram fits in eight.
template<int Groups>
__dpct_inline__ unsigned qwen4_prefix(sycl::nd_item<1> it, unsigned value, int* totals) {
    const auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id(), id = sg.get_group_linear_id();
    const unsigned local = sycl::exclusive_scan_over_group(sg, value, sycl::plus<unsigned>());
    if (lane == 31 && id < Groups) totals[id] = sycl::bit_cast<int>(local + value);
    it.barrier(sycl::access::fence_space::local_space);
    const unsigned sum = lane < Groups ? sycl::bit_cast<unsigned>(totals[lane]) : 0u;
    const auto offsets = sycl::exclusive_scan_over_group(sg, sum, sycl::plus<unsigned>());
    return local + sycl::group_broadcast(sg, offsets, id);
}

// At most one selected block can be partial. Once the live bin has
// at most 32 * R cells, it therefore contains at most 32 keys. Use the
// 32 subgroups to compare those keys directly, one candidate per subgroup.
// Only the score and the number of strictly greater cells matter here.
// The final prefix scan below still resolves equal scores by input order.
template<int Keys, class Weight>
__dpct_inline__ void qwen4_cutoff(sycl::nd_item<1> it, int* bins, int& cursor, const uint32_t (&keys)[Keys],
                                  int begin, Weight weight, int width, uint32_t& prefix, uint32_t& mask, int& above) {
#pragma unroll
    for (int j = 0; j < Keys; ++j) {
        const int cells = weight(begin + j);
        if (cells && (keys[j] & mask) == prefix) {
            const int slot = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                               sycl::access::address_space::local_space>(cursor).fetch_add(1);
            bins[slot] = sycl::bit_cast<int>(keys[j]);
            bins[32 + slot] = cells;
        }
    }
    it.barrier(sycl::access::fence_space::local_space);
    const auto sg = it.get_sub_group();
    const int row = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
    const int n = cursor, cells = lane < n ? bins[32 + lane] : 0;
    // Unoccupied lanes can read their previous histogram bin. A zero
    // weight excludes them from both counts and the tie winner.
    const unsigned value = unsigned(bins[row]), other = unsigned(bins[lane]);
    const unsigned pair = other > value ? unsigned(cells) : other == value ? unsigned(cells) << 16 : 0u;
    const auto total = sycl::reduce_over_group(sg, pair, sycl::plus<unsigned>());
    const int first = sycl::reduce_over_group(sg, cells && other == value ? lane : 32, sycl::minimum<int>());
    const int start = above + int(total & 65535u);
    if (!lane && row == first && start < width && start + int(total >> 16) >= width) {
        bins[64] = sycl::bit_cast<int>(value);
        bins[65] = start;
    }
    it.barrier(sycl::access::fence_space::local_space);
    prefix = unsigned(bins[64]);
    above = bins[65];
    mask = ~0u;
}


template<int Keys, int Threads>
__dpct_inline__ void select_live_blocks(sycl::nd_item<1> it, int* bins, const float* scores, int64_t stride,
                                        int cells, int full, int width, int32_t* out) {
    constexpr int threads = Threads, stripes = 8;
    constexpr bool wide = threads == 1024 && Keys > 2;
    constexpr int bits = wide ? 10 : 8, radix = 1 << bits, control = stripes * radix;
    constexpr int counter = control + 3 + radix / 32;
    const auto group = it.get_group();
    const int query = it.get_group_linear_id(), t = it.get_local_linear_id();
    const int per = threads == 1024 ? Keys : (full + 1 + threads - 1) / threads;
    const int begin = t * per;
    auto weight = [&](int b) { return b < full ? R : b == full ? cells - full * R : 0; };
    uint32_t key[Keys];
#pragma unroll
    for (int j = 0; j < Keys; ++j)
        key[j] = j < per && begin + j <= full ? order_key(scores[int64_t(query) * stride + begin + j]) : 0;
    uint32_t prefix = 0, mask = 0;
    int above = 0;
    // Narrow the first histogram around one score. An interior winner resolves
    // the high 15 or 17 bits. Restart at the top for a saturated cutoff.
    constexpr int first_shift = threads == 1024 ? 25 - bits : 24;
    const int center = int(order_key(scores[int64_t(query) * stride]) >> first_shift);
    const int base = center - radix / 2;
    bool first = threads == 1024;
    for (int shift = first_shift; ; ) {
#pragma unroll
        for (int w = 0; w < control; w += threads) bins[w + t] = 0;
        // The lowest saturated bin has no effect on the ranks above it.
        // If no higher bin reaches the requested width, restart with all bits.
        if (wide && first && !t) bins[control] = 0;
        it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int j = 0; j < Keys; ++j) {
            if (j < per && (key[j] & mask) == prefix) {
                const int count = weight(begin + j);
                if (count) {
                    const int raw = int(key[j] >> shift);
                    const unsigned digit = first ? unsigned(sycl::clamp(raw - base, 0, (radix - 1))) : unsigned(raw & (radix - 1));
                    if (wide && first && !digit) continue;
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(bins[(t / (threads / stripes)) * radix + digit]).fetch_add(count);
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        const int digit = (radix - 1) - t;
        int count = 0;
#pragma unroll
        for (int w = 0; w < stripes; ++w)
            if (t < radix) count += bins[w * radix + digit];
        int before = above;
        if constexpr (threads == 1024) before += qwen4_prefix<radix / 32>(it, count, bins + control + 3);
        else before += sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
        if (before < width && before + count >= width) {
            bins[control] = digit;
            bins[control + 1] = before;
            // Only the final block can be partial. At most R cells
            // means a single block. An exact fit admits the whole
            // bin. Both can finish with the current digit mask.
            const bool complete = count <= R || before + count == width;
            if constexpr (threads == 1024) {
                bins[control + 2] = complete ? 0 : count;
                bins[counter] = 0;
            } else {
                bins[control + 2] = complete;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        const int digit_selected = bins[control];
        if (first && (digit_selected == 0 || digit_selected == (radix - 1))) {
            // A saturated bin spans several high digits. Resolve it with a full-width pass.
            first = false;
            shift = 32 - bits;
            continue;
        }
        prefix |= uint32_t(first ? digit_selected + base : digit_selected) << shift;
        mask = ~0u << shift;
        above = bins[control + 1];
        if constexpr (threads == 1024) {
            const int remaining = bins[control + 2];
            if (shift == 0 || !remaining) break;
            if (remaining <= 32 * R) {
                qwen4_cutoff(it, bins, bins[counter], key, begin, weight, width, prefix, mask, above);
                break;
            }
        } else {
            if (shift == 0 || bins[control + 2]) break;
        }
        first = false;
        shift = sycl::max(0, shift - bits);
    }
    int greater = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Keys; ++j) {
        const int count = j < per ? weight(begin + j) : 0;
        if ((key[j] & mask) > prefix) greater += count;
        if ((key[j] & mask) == prefix) equal += count;
    }
    int ties, pos;
    if constexpr (threads == 1024) {
        // Both prefix counts fit in 16 bits. Scan the packed pair once
        // and clamp the tie prefix to the available room at the cutoff.
        static_assert(34 * 256 * R < 65536);
        const unsigned pair = unsigned(greater) | (unsigned(equal) << 16);
        const unsigned before = qwen4_prefix<32>(it, pair, bins);
        const int earlier = int(before >> 16), need = width - above;
        ties = sycl::clamp(need - earlier, 0, equal);
        pos = int(before & 65535u) + sycl::min(earlier, need);
    } else {
        const int earlier = sycl::exclusive_scan_over_group(group, equal, sycl::plus<int>());
        ties = sycl::clamp(width - above - earlier, 0, equal);
        pos = sycl::exclusive_scan_over_group(group, greater + ties, sycl::plus<int>());
    }
#pragma unroll
    for (int j = 0; j < Keys; ++j) {
        // Keep the register tile statically indexed through the last
        // key. A dynamic break can spill the key array on BMG.
        const int b = begin + j, count = j < per ? weight(b) : 0;
        int emit = 0;
        if ((key[j] & mask) > prefix) emit = count;
        else if ((key[j] & mask) == prefix) { emit = sycl::min(ties, count); ties -= emit; }
        if (emit == R) {
            const int i = b * R;
            out[pos] = i;
            out[pos + 1] = i + 1;
            out[pos + 2] = i + 2;
            out[pos + 3] = i + 3;
            pos += R;
        } else {
            for (int c = 0; c < emit; ++c) out[pos++] = b * R + c;
        }
    }
}

template<int Keys, int Threads = 256>
#else
// Each 256-thread work-group selects one query. Count cells rather
// than blocks and break ties in the original token order.
template<int Keys>
#endif
void qwen4_topk(strata::kprof::QP q, const float* scores, const int32_t* steps, int queries,
                int64_t stride, int64_t cap, int32_t* ids) {
#ifdef STRATA_Q4_LITE
    // There are only 1-8 queries in a resident B70 window. Use up to
    // nine keys per lane at the largest supported capacity.
    constexpr int threads = Threads, stripes = 8;
    static_assert(threads == 256 || threads == 1024);
    constexpr int subgroup = threads == 1024 ? 32 : 16;
    constexpr int radix = threads == 1024 && Keys > 2 ? 1024 : 256;
    constexpr int extra = threads == 1024 ? radix / 32 + 1 : 0;
#else
    // Eight independent histogram stripes, each shared by two SIMD16 subgroups.
    constexpr int threads = 256, stripes = 8;
#endif
    q.submit([&](sycl::handler& h) {
#ifdef STRATA_Q4_LITE
        sycl::local_accessor<int, 1> bins(stripes * radix + 3 + extra, h);
#else
        sycl::local_accessor<int, 1> bins(stripes * 256 + 3, h);
#endif
        h.parallel_for(sycl::nd_range<1>(size_t(queries) * threads, threads),
#ifdef STRATA_Q4_LITE
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(subgroup)]] {
#else
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#endif
            const int query = it.get_group_linear_id(), t = it.get_local_linear_id();
#ifndef STRATA_Q4_LITE
            const auto group = it.get_group();
#endif
            const auto* st = steps + query * kStepCount;
            const int cells = st[kStepNKv], full = st[kStepNBid], width = st[kStepWidth];
            auto* out = ids + int64_t(query) * cap;
            if (cells <= width) {
                for (int i = t; i < cells; i += threads) out[i] = i;
                return;
            }
#ifdef STRATA_Q4_LITE
            // The captured graph uses the capacity stride even when there
            // are few live blocks. Every lane sees the same query length.
            auto* scratch = bins.template get_multi_ptr<sycl::access::decorated::no>().get();
            if constexpr (threads == 1024) {
                if (full < 2 * threads) {
                    select_live_blocks<2, threads>(it, scratch, scores, stride, cells, full, width, out);
                    return;
#else
            const int per = (full + 1 + threads - 1) / threads, begin = t * per;
            auto weight = [&](int b) { return b < full ? R : b == full ? cells - full * R : 0; };
            uint32_t key[Keys];
#pragma unroll
            for (int j = 0; j < Keys; ++j)
                key[j] = j < per && begin + j <= full ? order_key(scores[int64_t(query) * stride + begin + j]) : 0;
            uint32_t prefix = 0, mask = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
                for (int w = 0; w < stripes; ++w) bins[w * 256 + t] = 0;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int j = 0; j < Keys; ++j) {
                    if (j < per && (key[j] & mask) == prefix) {
                        const int count = weight(begin + j);
                        if (count) {
                            const unsigned digit = (key[j] >> shift) & 255u;
                            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(bins[(t / 32) * 256 + digit]).fetch_add(count);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int digit = 255 - t;
                int count = 0;
#pragma unroll
                for (int w = 0; w < stripes; ++w) count += bins[w * 256 + digit];
                const int before = above + sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
                if (before < width && before + count >= width) {
                    bins[stripes * 256] = digit;
                    bins[stripes * 256 + 1] = before;
                    // Only the final block can be partial. At most R cells
                    // means a single block. An exact fit admits the whole
                    // bin. Both can finish with the current digit mask.
                    bins[stripes * 256 + 2] = count <= R || before + count == width;
                }
                it.barrier(sycl::access::fence_space::local_space);
                prefix |= uint32_t(bins[stripes * 256]) << shift;
                mask |= 255u << shift;
                above = bins[stripes * 256 + 1];
                if (bins[stripes * 256 + 2]) break;
                it.barrier(sycl::access::fence_space::local_space);
            }
            int greater = 0, equal = 0;
#pragma unroll
            for (int j = 0; j < Keys; ++j) {
                const int count = j < per ? weight(begin + j) : 0;
                if ((key[j] & mask) > prefix) greater += count;
                if ((key[j] & mask) == prefix) equal += count;
            }
            const int earlier = sycl::exclusive_scan_over_group(group, equal, sycl::plus<int>());
            int ties = sycl::clamp(width - above - earlier, 0, equal);
            int pos = sycl::exclusive_scan_over_group(group, greater + ties, sycl::plus<int>());
#pragma unroll
            for (int j = 0; j < Keys; ++j) {
                // Keep the register tile statically indexed through the last
                // key. A dynamic break spills the 34-key array on BMG.
                const int b = begin + j, count = j < per ? weight(b) : 0;
                int emit = 0;
                if ((key[j] & mask) > prefix) emit = count;
                else if ((key[j] & mask) == prefix) { emit = sycl::min(ties, count); ties -= emit; }
                if (emit == R) {
                    const int i = b * R;
                    out[pos] = i;
                    out[pos + 1] = i + 1;
                    out[pos + 2] = i + 2;
                    out[pos + 3] = i + 3;
                    pos += R;
                } else {
                    for (int c = 0; c < emit; ++c) out[pos++] = b * R + c;
#endif
                }
            }
#ifdef STRATA_Q4_LITE
            select_live_blocks<Keys, threads>(it, scratch, scores, stride, cells, full, width, out);
#endif
        });
    });
}

bool native_shape(const QsaShapes& shape) {
    return shape.n_head == 16 && shape.n_head_kv == 2 && shape.head_dim == 256 &&
           shape.idx_dim == IDX_DIM && shape.idx_n_head == IDX_HEADS && shape.idx_block == R &&
           shape.idx_top_k == 2048;
}
} // namespace q4s_select_detail

bool q4s_block_scores(const float* pooled, const float* dead, const float* query, const int32_t* steps,
                      int64_t nq, int64_t stride, const QsaShapes& shape, float* out, void* stream, int64_t active_blocks) {
    // One rollback restores both the original scoring and selection dispatch.
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (old || !q4s_select_detail::native_shape(shape) || !pooled || !dead || !query || !steps || !out || nq <= 0 ||
        active_blocks < 0 || active_blocks > stride ||
        ((reinterpret_cast<uintptr_t>(pooled) | reinterpret_cast<uintptr_t>(dead) |
          reinterpret_cast<uintptr_t>(query)) & 15u)) return false;
    auto* q = strata::q_of(stream);
    if (active_blocks > 0) {
        if (nq < 128 || nq > 256 || active_blocks <= 512 || active_blocks >= 2048) return false;
        q4s_select_detail::qwen4_prompt_scores(pooled, dead, query, steps, nq, stride, active_blocks, out,
                            strata::kprof::kp(q, __FILE__, __func__, __LINE__));
        return true;
    }
    static const bool standard = !std::getenv("STRATA_SCORES_MULTI") && !std::getenv("STRATA_QSA_EARLY_EXIT") &&
                                 !std::getenv("STRATA_QSA_SCORES_TRANSPOSED");
    if (!standard || nq > MQ || stride <= 4096 || stride > 34 * 256) return false;
#ifdef STRATA_Q4_LITE
    auto queue = strata::kprof::kp(q, __FILE__, __func__, __LINE__);
    auto run = [&]<int Rows>() {
        q4s_select_detail::qwen4_decode_scores16<Rows>(queue, pooled, dead, query, steps, int(nq), stride, out);
    };
#ifdef STRATA_Q4_LITE
    if (nq <= 8 && ((qwen4_bmg::resident() && strata::kqp_b70::enabled(q->get_device())) || qwen4_bmg::partial_q4s())) {
#else
    if (nq <= 8 && qwen4_bmg::resident() && strata::kqp_b70::enabled(q->get_device())) {
#endif
        switch (nq) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
        default: return false;
        }
    } else {
        run.template operator()<0>();
    }
#else
    q4s_select_detail::qwen4_decode_scores16(strata::kprof::kp(q, __FILE__, __func__, __LINE__), pooled, dead, query, steps,
                          int(nq), stride, out);
#endif
    return true;
}

bool q4s_default_topk() {
    static const bool standard = !std::getenv("STRATA_TOPK_OLD") && !std::getenv("STRATA_TOPK_STREAM") &&
                                 !std::getenv("STRATA_QSA_TOPK_SCAN") && !std::getenv("STRATA_TOPK_ACTIVE_ANY") &&
                                 !std::getenv("STRATA_TOPK_CAPACITY_GUARD");
    return standard;
}

bool q4s_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t stride, int64_t cap,
                    const QsaShapes& shape, int32_t* out, void* stream, int64_t active_blocks) {
    const auto bound = active_blocks > 0 ? active_blocks : stride;
    if (!q4s_default_topk() || !q4s_select_detail::native_shape(shape) || !scores || !steps || !out || active_blocks < 0 ||
        cap != 2051 || nq < 1 || nq > (active_blocks ? 256 : MQ) ||
        bound <= 0 || bound > stride || bound > 34 * 256) return false;
    auto q = strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__);
    if (bound <= 1024) q4s_select_detail::qwen4_topk<4>(q, scores, steps, int(nq), stride, cap, out);
    else if (bound <= 2048) q4s_select_detail::qwen4_topk<8>(q, scores, steps, int(nq), stride, cap, out);
    else if (bound <= 4096) q4s_select_detail::qwen4_topk<16>(q, scores, steps, int(nq), stride, cap, out);
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
    else if (!active_blocks && nq <= 8 &&
             ((qwen4_bmg::resident() && strata::kqp_b70::enabled(strata::q_of(stream)->get_device())) ||
              qwen4_bmg::partial_q4s()) &&
#else
    else if (!active_blocks && nq <= 8 && qwen4_bmg::resident() &&
             strata::kqp_b70::enabled(strata::q_of(stream)->get_device()) &&
#endif
             strata::q_of(stream)->get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024)
        q4s_select_detail::qwen4_topk<9, 1024>(q, scores, steps, int(nq), stride, cap, out);
#endif
    else q4s_select_detail::qwen4_topk<34>(q, scores, steps, int(nq), stride, cap, out);
    return true;
}
#endif

// Qwen4 on Xe2: one thread per radix bin. The workgroup scans all 256
// bin counts together; the final two scans emit ties in original cell order.
template<int Keys>
void qwen4_topk(strata::kprof::QP q, const float* scores, const int32_t* steps, int queries,
                int64_t stride, int64_t cap, int32_t* ids) {
    constexpr int threads = 256, subgroups = 8;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> bins(subgroups * 256 + 2, h);
        h.parallel_for(sycl::nd_range<1>(size_t(queries) * threads, threads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int query = it.get_group_linear_id(), t = it.get_local_linear_id();
            const auto group = it.get_group();
            const auto* st = steps + query * kStepCount;
            const int cells = st[kStepNKv], full = st[kStepNBid], width = st[kStepWidth];
            auto* out = ids + int64_t(query) * cap;
            if (cells <= width) {
                for (int i = t; i < cells; i += threads) out[i] = i;
                return;
            }
            const int per = (full + 1 + threads - 1) / threads, begin = t * per;
            auto weight = [&](int b) { return b < full ? R : b == full ? cells - full * R : 0; };
            uint32_t key[Keys];
#pragma unroll
            for (int j = 0; j < Keys; ++j)
                key[j] = j < per && begin + j <= full ? order_key(scores[int64_t(query) * stride + begin + j]) : 0;
            uint32_t prefix = 0, mask = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
                for (int w = 0; w < subgroups; ++w) bins[w * 256 + t] = 0;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int j = 0; j < Keys; ++j) {
                    if (j < per && (key[j] & mask) == prefix) {
                        const int count = weight(begin + j);
                        if (count) {
                            const unsigned digit = (key[j] >> shift) & 255u;
                            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(bins[(t / 32) * 256 + digit]).fetch_add(count);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int digit = 255 - t;
                int count = 0;
#pragma unroll
                for (int w = 0; w < subgroups; ++w) count += bins[w * 256 + digit];
                const int before = above + sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
                if (before < width && before + count >= width) {
                    bins[subgroups * 256] = digit;
                    bins[subgroups * 256 + 1] = before;
                }
                it.barrier(sycl::access::fence_space::local_space);
                prefix |= uint32_t(bins[subgroups * 256]) << shift;
                mask |= 255u << shift;
                above = bins[subgroups * 256 + 1];
                it.barrier(sycl::access::fence_space::local_space);
            }
            int greater = 0, equal = 0;
#pragma unroll
            for (int j = 0; j < Keys; ++j) {
                const int count = j < per ? weight(begin + j) : 0;
                if (key[j] > prefix) greater += count;
                if (key[j] == prefix) equal += count;
            }
            const int earlier = sycl::exclusive_scan_over_group(group, equal, sycl::plus<int>());
            int ties = sycl::clamp(width - above - earlier, 0, equal);
            int pos = sycl::exclusive_scan_over_group(group, greater + ties, sycl::plus<int>());
#pragma unroll
            for (int j = 0; j < Keys; ++j) {
                if (j >= per) break;
                const int b = begin + j, count = weight(b);
                int emit = 0;
                if (key[j] > prefix) emit = count;
                else if (key[j] == prefix) { emit = sycl::min(ties, count); ties -= emit; }
                for (int c = 0; c < emit; ++c) out[pos++] = b * R + c;
            }
        });
    });
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else (CUDA) the same threads
    // reading them from memory; the same ids. STRATA_TOPK_OLD=1: the original kernel
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
#if !defined(__HIPCC__)
    // sm_90+: a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids.
    // STRATA_QSA_CLUSTER=0: the one-CTA kernels below
    static const bool cluster = [] {
        const char* v = std::getenv("STRATA_QSA_CLUSTER");
        return !v || std::atoi(v) != 0;
    }();
    if (cluster && !old && nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#endif
    // the blocks a query can have: the call's active count when the caller knows it (the prompt path), else the capacity.
    // Decode (no count) keeps the capacity rule and the original register width: nothing changes there.
#if defined(__HIPCC__)
    const bool counted = active_blocks > 0;
#else
    // Turing: --max-context 262144 makes the stride 65538, even while a 131K prompt's active blocks fit in
    // TK_T * TK_PER registers. Use the prefill bound on sm_75, keeping max_blocks as the score-row stride.
    // Other CUDA devices keep 0.1.32's capacity rule: #337 was measured on RDNA4, and RTX 5070 64K prompts were
    // 1-3% slower. Decode/captured graphs omit the bound and never query the device here.
    static const bool capacity_guard = std::getenv("STRATA_TOPK_CAPACITY_GUARD") != nullptr;
    // STRATA_TOPK_ACTIVE_ANY=1 (tests): the Turing dispatch on any CUDA card, so qsa_topk_active_parity checks it
    // on whatever card runs the tests (the kernels are the same on every architecture)
    static const bool any_card = [] { const char* v = std::getenv("STRATA_TOPK_ACTIVE_ANY"); return v && v[0] == '1'; }();
    const bool counted = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks &&
                         (any_card || topk_active_turing_device());
#endif
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
#if defined(__HIPCC__)
    constexpr int64_t kRegMinBlocks = 7168;   // gfx1201: below ~28K cells the 1,024-thread kernel's fixed cost loses to the ref
    const bool too_small = counted && reach < kRegMinBlocks;
    if (old || too_small || reach > fit) {
#else
    constexpr int64_t kWideMinBlocks = 4608;   // RTX 3060: a prompt batch below ~18K cells is faster on the ref
    const bool too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks;
    if (old || too_small) {
#endif
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    const int64_t bound = active_blocks > 0 && active_blocks <= max_blocks ? active_blocks : max_blocks;
    // The smaller workgroup leaves more room for concurrent queries. Bound
    // register storage by the largest score row this submission can see.
    const bool long_prefill = active_blocks > 4096 && bound <= 34 * 256;
    const bool long_decode_topk = qwen4_bmg::qsa();
    const bool long_decode = long_decode_topk && active_blocks <= 0 && nq <= 8 && bound <= 34 * 256;
    if ((bound <= 4096 || long_prefill || long_decode) && qwen4_bmg::qsa() && qwen4_bmg::verify(strata::q_of(stream)->get_device())) {
        auto queue = strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__);
        if (bound <= 1024) qwen4_topk<4>(queue, scores, steps, int(nq), max_blocks, cap, ids);
        else if (bound <= 2048) qwen4_topk<8>(queue, scores, steps, int(nq), max_blocks, cap, ids);
        else if (bound <= 4096) qwen4_topk<16>(queue, scores, steps, int(nq), max_blocks, cap, ids);
        else qwen4_topk<34>(queue, scores, steps, int(nq), max_blocks, cap, ids);
        return;
    }
#if !defined(__HIPCC__)
    // Turing prefill (the `counted` bound) above ~90K cells (22,528 blocks): the wide kernel, which reads the keys
    // coalesced, instead of the register kernel's uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms); the
    // same ids.  STRATA_TOPK_STREAM=0 restores the register kernel there.
    static const bool turing_wide = [] {
        const char* v = std::getenv("STRATA_TOPK_STREAM");
        return v == nullptr || v[0] != '0';
    }();
    if (topk_scan_on() && (reach > fit || (turing_wide && counted && reach > 22528))) {   // opt-in: the same ids
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)->template parallel_for<qsa_topk_wide_scan_k>(
            sycl::nd_range<3>(sycl::range(1, 1, (unsigned)nq) * sycl::range(1, 1, TK_T), sycl::range(1, 1, TK_T)),
            exp_props, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                block_topk_wide_kernel<true>(scores, steps, max_blocks, cap, ids);
            });
        return;
    }
    if (reach > fit || (turing_wide && counted && reach > 22528))   // past the register kernel's reach, or Turing's band
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<
                dpct_kernel_name<class block_topk_wide_kernel_5162c4>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)nq) *
                                      sycl::range(1, 1, TK_T),
                                  sycl::range(1, 1, TK_T)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        block_topk_wide_kernel(scores, steps, max_blocks, cap,
                                               ids);
                    });
    } else
#endif
        if (reach <= (int64_t)TK_T * TK_PER)
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
    {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class block_topk_reg_kernel_6ae5f0,
                                            dpct_kernel_scalar<TK_PER>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)nq) *
                                      sycl::range(1, 1, TK_T),
                                  sycl::range(1, 1, TK_T)),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        block_topk_reg_kernel<TK_PER>(scores, steps, max_blocks,
                                                      cap, ids);
                    });
    } else
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed
    the limit. To get the device limit, query
    info::device::max_work_group_size. Adjust the work-group size if needed.
    */
    {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class block_topk_reg_kernel_10a848,
                                            dpct_kernel_scalar<TK_PER_MAX>>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)nq) *
                                      sycl::range(1, 1, TK_T),
                                  sycl::range(1, 1, TK_T)),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        block_topk_reg_kernel<TK_PER_MAX>(scores, steps,
                                                          max_blocks, cap, ids);
                    });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}

void qsa_block_scores_batch_indirect(const SyclQsaSlotDesc* qsa_slots, int n_slots, int qi, int n_qsa,
                                     const int32_t* brow, int n_rows, const float* q_idx,
                                     const int32_t* steps, int64_t max_blocks, const QsaShapes& s,
                                     float* scores, void* stream) {
    if (n_rows <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_batch_indirect: unsupported geometry\n");
        std::exit(1);
    }
    const unsigned blocks_x = (unsigned) ((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class qsa_block_scores_batch_ind_k>>(
            sycl::nd_range<3>(sycl::range(1, (unsigned) n_rows, blocks_x * SCORE_WARPS * 32),
                              sycl::range(1, 1, SCORE_WARPS * 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                const int64_t row = (int64_t) item_ct1.get_group(1);
                const int slot = brow[row];
                if (slot < 0 || slot >= n_slots) return;
                const SyclQsaSlotDesc& d = qsa_slots[(size_t) slot * (size_t) n_qsa + (size_t) qi];
                block_scores_kernel(d.idx_pooled, d.idx_dead, q_idx, steps, max_blocks, scores);
            });
}

}  // namespace strata::kernels
