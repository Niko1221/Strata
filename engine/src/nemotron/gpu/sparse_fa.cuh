// gpu: block-sparse flash-attention prefill (W9 SPARSE-NEMO, STRATA_NEMO_SPARSE) - fork-only logic, kept out of
// fa.cuh so the dense kernel and the decode path stay byte-for-byte the ones they were.
//
// The idea: every row block of Qs queries scores the causal 256-position K/V blocks by its pooled query
// (the mean of the block's query heads over its Qs rows) against the pooled K of each block (the mean of the
// block's positions), keeps the top-k blocks plus the local window (the two blocks holding the last row) plus
// the sink block 0, and the FA kernel walks only those blocks. The causal mask inside the kernel is unchanged,
// so a row never sees a position past its own; the selection is per row block, which is what the FA kernel's
// row blocks (blockIdx.x * Qs queries, kG heads of one KV head) already share their KV walk with.
//
// Layouts, all as nemofa expects them:
//   Q   [T][H][HD] f16      (d_qh, the k_f32_to_f16 of the chunk)
//   K,V [HKV][P][HD] f16    (d_kpack / d_vpack, the k_pack_kv of the visible prefix)
//   pool [nb][HKV][HD] f16  (d_kpool, nb = ceil(P / 256), this file's k_pool_kv)
//   list [ceil(T/Qs)][HKV][blist_stride] i32, -1 padded (d_blist, k_block_select)
//
// Gate: STRATA_NEMO_SPARSE = k (top-k blocks, 0 or unset = off, the caller keeps the dense launch), active
// only for P > kSparseMinP and the nemofa geometry (H = 32, HKV = 2, HD = 128). ON changes the output by
// design (an approximation of the dense attention); determinism per env setting is kept.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

#include "fa.cuh"

namespace nemosparse {

using nemofa::Args;
using nemofa::Cfg;
using nemofa::Shape;
using nemofa::SmemLoT;
using nemofa::SmemT;
using nemofa::Variant;

constexpr int kSparseBlock = 256;        // positions per selected block (4 slices of 64, 8 of 32, 16 of 16)
constexpr int kSparseWin = 2;            // local window: the blocks holding the row block's last row
constexpr int kSparseMinP = 4096;        // below this prefix the selection cost outweighs the savings
constexpr int kSparseMaxNb = 1024;       // max_ctx / 256 + 1: the selection's shared score array is this big
constexpr int kSparseMaxList = 128;      // top-k cap plus the window entries the list can hold

// STRATA_NEMO_SPARSE = k: the top-k blocks per row block; 0 or unset keeps the dense path
static inline int sparse_topk() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMO_SPARSE");
        if (!s) return 0;
        const int k = std::atoi(s);
        if (k < 1) return 0;
        return std::min(k, kSparseMaxList - kSparseWin);
    }();
    return v;
}

// the queries a row block owns, for the selection to use the very same row blocks as the FA kernel
static inline int tile_qs(Variant v) {
    switch (v) {
    case nemofa::k8x32:
    case nemofa::k8x64:
    case nemofa::k8x16: return 8;
    case nemofa::k16x16:
    case nemofa::k16x32: return 16;
    case nemofa::k12x64: return 12;
    case nemofa::k2x32: return 2;
    case nemofa::k1x64: return 1;
    default: return 4;   // k4x32, k4x64, k4x16, k4x32lo
    }
}

// pooled K: one block per (256-position block, KV head), HD threads, each the mean of its dimension over the
// block's positions (the tail block averages over what is left). Reads are coalesced: the HD threads of a
// position read one contiguous 256-byte row.
__global__ void k_pool_kv(const __half* __restrict__ kpack, __half* __restrict__ kpool, int P, int HD) {
    const int b = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const int r0 = b * kSparseBlock;
    const int cnt = min(kSparseBlock, P - r0);
    float s = 0.f;
    const __half* base = kpack + ((size_t)kvh * P + r0) * HD + d;
    for (int r = 0; r < cnt; ++r) s += __half2float(base[(size_t)r * HD]);
    kpool[((size_t)b * gridDim.y + kvh) * HD + d] = __float2half(s / (float)cnt);
}

// One block per (row block, KV head): pooled q of the block, scores against every causally visible pooled K
// block, then the top-k passes plus the forced window and sink, sorted ascending and written to the list.
// The argmax passes run over the 256 threads; everything else is a few dozen scalar steps on thread 0.
__global__ void k_block_select(const Args a, const __half* __restrict__ kpool, int* __restrict__ blist,
                               int blist_stride, int nb, int topk, int Qs) {
    __shared__ float pq[128];
    __shared__ float sc[kSparseMaxNb];
    __shared__ int list[kSparseMaxList];
    __shared__ float red[2][8];
    const int t = (int) threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int rb = blockIdx.x, kvh = blockIdx.y;
    const int i0 = rb * Qs;

    // pooled q: the mean of the block's rows over the kG query heads of this KV head
    const int rows = min(Qs, a.T - i0);
    for (int d = t; d < 128; d += blockDim.x) {
        float s = 0.f;
        for (int i = 0; i < rows; ++i)
            for (int g = 0; g < nemofa::kG; ++g)
                s += __half2float(a.Q[((size_t)(i0 + i) * a.H + kvh * nemofa::kG + g) * a.HD + d]);
        pq[d] = s / (float)(rows * nemofa::kG);
    }
    // the causally visible blocks: the block of the row block's last row caps the candidate range; the kernel's
    // mask already trims the per-row tails, so the selection only has to not drop a visible block
    const int b_max = min(nb - 1, (a.p0 + i0 + Qs - 1) / kSparseBlock);
    for (int b = t; b <= b_max; b += blockDim.x) {
        const __half* kp = kpool + ((size_t)b * gridDim.y + kvh) * 128;
        float s = 0.f;
        for (int d = 0; d < 128; ++d) s += pq[d] * __half2float(kp[d]);
        sc[b] = s;
    }
    __syncthreads();

    // forced entries (thread 0): the sink block 0 and the window blocks of the row block's last row
    int n = 0;
    auto add = [&](int b) {
        if (b < 0 || b >= nb) return;
        for (int j = 0; j < n; ++j)
            if (list[j] == b) return;
        if (n < kSparseMaxList) list[n++] = b;
    };
    if (t == 0) {
        add(0);
        add(b_max);
        add(b_max - 1);
    }
    __syncthreads();

    // top-k by score: kk parallel argmax passes, every thread in the reductions (a barrier inside a single
    // thread's branch would deadlock); a chosen block leaves the pool via sc = -INF
    const int kk = min(topk, b_max + 1);
    for (int p = 0; p < kk; ++p) {
        float bv = -INFINITY;
        int bb = -1;
        for (int b = t; b <= b_max; b += blockDim.x)
            if (sc[b] > bv) { bv = sc[b]; bb = b; }
        float wv = bv;
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 1));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 2));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 4));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 8));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 16));
        int cb = (bv == wv && bb >= 0) ? bb : 0x7fffffff;   // the smallest index holding the warp's max
        cb = min(cb, __shfl_xor_sync(0xffffffffu, cb, 1));
        cb = min(cb, __shfl_xor_sync(0xffffffffu, cb, 2));
        cb = min(cb, __shfl_xor_sync(0xffffffffu, cb, 4));
        cb = min(cb, __shfl_xor_sync(0xffffffffu, cb, 8));
        cb = min(cb, __shfl_xor_sync(0xffffffffu, cb, 16));
        if (lane == 0) { red[0][warp] = wv; red[1][warp] = cb; }
        __syncthreads();
        if (t == 0) {
            float gv = -INFINITY;
            int gb = 0x7fffffff;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) {
                if (red[0][w] > gv) { gv = red[0][w]; gb = red[1][w]; }
                else if (red[0][w] == gv && red[1][w] < gb) gb = red[1][w];
            }
            if (gb >= 0 && gb <= b_max) {
                add(gb);
                sc[gb] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (t == 0) {
        // ascending block order: the sparse kernel's slice loop walks the list in order
        for (int i = 1; i < n; ++i) {
            const int v = list[i];
            int j = i - 1;
            while (j >= 0 && list[j] > v) { list[j + 1] = list[j]; --j; }
            list[j + 1] = v;
        }
        int* dst = blist + ((size_t) rb * gridDim.y + kvh) * blist_stride;
        for (int e = 0; e < blist_stride; ++e) dst[e] = e < n ? list[e] : -1;
    }
}

// The dense kernel's body (fa.cuh k_fa_prefill) with one change: the slice loop walks the row block's selected
// 256-position blocks instead of the whole prefix. Prefill only - no decode split mode, no partials.
template <int Qs, int Slice, int Threads = Cfg<Qs, Slice>::Threads, bool F16LO = false>
__global__ void __launch_bounds__(Threads) k_fa_prefill_sparse(const Args a, const int* __restrict__ blist,
                                                               int blist_stride) {
    using C = Cfg<Qs, Slice, F16LO>;
    constexpr int kQs = C::Qs, kSlice = C::Slice, kRows = C::Rows, kThreads = C::Threads;
    constexpr int kScoreTiles = C::ScoreTiles, kPvTiles = C::PvTiles, kPvCols = C::PvCols;
    constexpr int kWarpPerM = C::WarpPerM;

    extern __shared__ __align__(16) unsigned char raw[];
    SmemT<C>& S = *reinterpret_cast<SmemT<C>*>(raw);
    SmemLoT<C>* Sl = nullptr;
    if constexpr (C::F16LO)
        Sl = reinterpret_cast<SmemLoT<C>*>(raw + sizeof(SmemT<C>));
    const int t = (int) threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int i0 = blockIdx.x * kQs;
    const int kvh = blockIdx.y;
    const int m = warp / kWarpPerM, nhalf = warp % kWarpPerM;
    const float scl2 = a.scale * 1.4426950408889634f;
    unsigned long long ph[5] = {0, 0, 0, 0, 0}, tick = a.prof ? clock64() : 0;
#define NS_PHASE(k) if (a.prof) { const unsigned long long n_ = clock64(); ph[k] += n_ - tick; tick = n_; }

    for (int x = t; x < kRows * (128 / 8); x += kThreads) {
        const int r = x / (128 / 8), c8 = (x % (128 / 8)) * 8;
        const int i = r / nemofa::kG, g = r % nemofa::kG, qrow = i0 + i;
        __half* dst = &S.q[r][c8];
        if (qrow < a.T)
            *reinterpret_cast<uint4*>(dst) =
                __ldg(reinterpret_cast<const uint4*>(a.Q + ((size_t) qrow * a.H + kvh * nemofa::kG + g) * a.HD + c8));
        else
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
    const int row0 = m * 16 + gid;
    float m0 = -INFINITY, m8 = -INFINITY;
    for (int x = t; x < kRows * 2; x += kThreads) (&S.lsum[0][0])[x] = 0.f;
    __syncthreads();

    // the row block's block list, read once by thread 0 (blist_stride entries, -1 padded)
    __shared__ int blist_sh[kSparseMaxList];
    __shared__ int nlist_sh;
    if (t == 0) {
        const int* src = blist + ((size_t) blockIdx.x * gridDim.y + kvh) * blist_stride;
        int n = 0;
        for (; n < kSparseMaxList && n < blist_stride; ++n) {
            if (src[n] < 0) break;
            blist_sh[n] = src[n];
        }
        nlist_sh = n;
    }
    __syncthreads();

    float acc[kPvTiles][4];
#pragma unroll
    for (int j = 0; j < kPvTiles; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;

    for (int e = 0; e < nlist_sh; ++e) {
        const int c_blk = blist_sh[e] * kSparseBlock;
        const int c_stop = c_blk + kSparseBlock < a.P ? c_blk + kSparseBlock : a.P;
        for (int c0 = c_blk; c0 < c_stop; c0 += kSlice) {
            const int ncol = c_stop - c0 < kSlice ? c_stop - c0 : kSlice;
            // ---- the slice's K into S.kv
            for (int x = t; x < kSlice * (128 / 8); x += kThreads) {
                const int r = x / (128 / 8), c8 = (x % (128 / 8)) * 8;
                uint4 kv0 = make_uint4(0, 0, 0, 0);
                if (r < ncol)
                    kv0 = __ldg(reinterpret_cast<const uint4*>(
                        a.K + (size_t) (c0 + r) * a.kv_row_stride + c8 + (size_t) kvh * a.kv_head_stride));
                *reinterpret_cast<uint4*>(&S.kv[r][c8]) = kv0;
            }
            __syncthreads();
            NS_PHASE(0);

            // ---- q.k
            float cq[kScoreTiles][4];
#pragma unroll
            for (int j = 0; j < kScoreTiles; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) cq[j][e] = 0.f;
            for (int k0 = 0; k0 < 128; k0 += 16) {
                uint32_t qa[4];
                nemofa::ldm_x4(qa, &S.q[m * 16 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
#pragma unroll
                for (int nn = 0; nn < kScoreTiles; ++nn) {
                    const int n = nhalf * kScoreTiles + nn;
                    uint32_t kb[2];
                    nemofa::ldm_x2(kb, &S.kv[n * 8 + (lane & 7)][k0 + (((lane >> 3) & 1) << 3)]);
                    nemofa::mma16816(cq[nn], qa, kb);
                }
            }
            __syncthreads();
            NS_PHASE(1);

            // ---- the slice's V into S.kv; the scores go straight from the fragments to p = exp2(s - m)
            for (int x = t; x < kSlice * (128 / 8); x += kThreads) {
                const int r = x / (128 / 8), c8 = (x % (128 / 8)) * 8;
                uint4 vv = make_uint4(0, 0, 0, 0);
                if (r < ncol)
                    vv = __ldg(reinterpret_cast<const uint4*>(
                        a.V + (size_t) (c0 + r) * a.kv_row_stride + c8 + (size_t) kvh * a.kv_head_stride));
                *reinterpret_cast<uint4*>(&S.kv[r][c8]) = vv;
            }
            NS_PHASE(2);
            float r0, r8;
            {
                const int row8 = row0 + 8;
                const int qpos0 = a.p0 + i0 + row0 / nemofa::kG, qpos8 = a.p0 + i0 + row8 / nemofa::kG;
                float sv[kScoreTiles][4], mx0 = -INFINITY, mx8 = -INFINITY;
#pragma unroll
                for (int nn = 0; nn < kScoreTiles; ++nn) {
                    const int n = nhalf * kScoreTiles + nn;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int col = n * 8 + 2 * tig + (e & 1);
                        const float s = cq[nn][e] * scl2;
                        if (col < ncol && c0 + col <= (e >= 2 ? qpos8 : qpos0)) {
                            sv[nn][e] = s;
                            if (e >= 2) mx8 = fmaxf(mx8, s); else mx0 = fmaxf(mx0, s);
                        } else {
                            sv[nn][e] = -INFINITY;
                        }
                    }
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 1));
                mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 2));
                if (tig == 0) {
                    S.mx[row0][nhalf] = mx0;
                    S.mx[row8][nhalf] = mx8;
                }
                __syncthreads();
                const float mh0 = kWarpPerM > 1 ? S.mx[row0][1] : S.mx[row0][0];
                const float mh8 = kWarpPerM > 1 ? S.mx[row8][1] : S.mx[row8][0];
                const float mn0 = fmaxf(m0, fmaxf(S.mx[row0][0], mh0));
                const float mn8 = fmaxf(m8, fmaxf(S.mx[row8][0], mh8));
                r0 = m0 == -INFINITY ? 0.f : exp2f(m0 - mn0);
                r8 = m8 == -INFINITY ? 0.f : exp2f(m8 - mn8);
                m0 = mn0;
                m8 = mn8;
                float ps0 = 0.f, ps8 = 0.f;
#pragma unroll
                for (int nn = 0; nn < kScoreTiles; ++nn) {
                    const int n = nhalf * kScoreTiles + nn;
                    float pv[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        pv[e] = sv[nn][e] == -INFINITY ? 0.f : exp2f(sv[nn][e] - (e >= 2 ? mn8 : mn0));
                    __half2 h01 = __floats2half2_rn(pv[0], pv[1]);
                    __half2 h23 = __floats2half2_rn(pv[2], pv[3]);
                    *reinterpret_cast<__half2*>(&S.p[row0][n * 8 + 2 * tig]) = h01;
                    *reinterpret_cast<__half2*>(&S.p[row0 + 8][n * 8 + 2 * tig]) = h23;
                    if constexpr (C::F16LO) {
                        const float l0 = pv[0] - __half2float(__low2half(h01));
                        const float l1 = pv[1] - __half2float(__high2half(h01));
                        const float l2 = pv[2] - __half2float(__low2half(h23));
                        const float l3 = pv[3] - __half2float(__high2half(h23));
                        *reinterpret_cast<__half2*>(&Sl->p_lo[row0][n * 8 + 2 * tig]) = __floats2half2_rn(l0, l1);
                        *reinterpret_cast<__half2*>(&Sl->p_lo[row0 + 8][n * 8 + 2 * tig]) = __floats2half2_rn(l2, l3);
                    }
                    ps0 += pv[0] + pv[1];
                    ps8 += pv[2] + pv[3];
                }
                ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
                ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
                ps8 += __shfl_xor_sync(0xffffffffu, ps8, 1);
                ps8 += __shfl_xor_sync(0xffffffffu, ps8, 2);
                if (tig == 0) {
                    S.lsum[row0][nhalf] = fmaf(S.lsum[row0][nhalf], r0, ps0);
                    S.lsum[row8][nhalf] = fmaf(S.lsum[row8][nhalf], r8, ps8);
                }
            }
            __syncthreads();
            NS_PHASE(3);

            // ---- p.v
#pragma unroll
            for (int j = 0; j < kPvTiles; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[j][e] *= (e >= 2 ? r8 : r0);
            for (int k0 = 0; k0 < kSlice; k0 += 16) {
                uint32_t pa[4];
                nemofa::ldm_x4(pa, &S.p[m * 16 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
#pragma unroll
                for (int nn = 0; nn < kPvTiles; ++nn) {
                    const int d = nhalf * kPvCols + nn * 8;
                    uint32_t vb[2];
                    nemofa::ldm_x2t(vb, &S.kv[k0 + (lane & 15)][d]);
                    nemofa::mma16816(acc[nn], pa, vb);
                }
            }
            if constexpr (C::F16LO) {
                for (int k0 = 0; k0 < kSlice; k0 += 16) {
                    uint32_t pa[4];
                    nemofa::ldm_x4(pa, &Sl->p_lo[m * 16 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
#pragma unroll
                    for (int nn = 0; nn < kPvTiles; ++nn) {
                        const int d = nhalf * kPvCols + nn * 8;
                        uint32_t vb[2];
                        nemofa::ldm_x2t(vb, &S.kv[k0 + (lane & 15)][d]);
                        nemofa::mma16816(acc[nn], pa, vb);
                    }
                }
            }
            __syncthreads();
            NS_PHASE(4);
        }
    }
    if (a.prof && threadIdx.x == 0)
        for (int k_ = 0; k_ < 5; ++k_) atomicAdd(&a.prof[k_], ph[k_]);

    // ---- O = acc / lsum, in the [T][H][HD] layout
    const float ld0 = S.lsum[row0][0] + (kWarpPerM > 1 ? S.lsum[row0][1] : 0.f);
    const float ld8 = S.lsum[row0 + 8][0] + (kWarpPerM > 1 ? S.lsum[row0 + 8][1] : 0.f);
#pragma unroll
    for (int nn = 0; nn < kPvTiles; ++nn) {
        const int d = nhalf * kPvCols + nn * 8;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = m * 16 + gid + (e >= 2 ? 8 : 0);
            const int col = d + 2 * tig + (e & 1);
            const int i = row / nemofa::kG, g = row % nemofa::kG, qrow = i0 + i;
            if (qrow < a.T)
                a.O[((size_t) qrow * a.H + kvh * nemofa::kG + g) * a.HD + col] = acc[nn][e] / (e >= 2 ? ld8 : ld0);
        }
    }
}

template <int Qs, int Slice, bool F16LO = false>
inline bool launch_one_sparse(const Shape& sh, cudaStream_t st, const Args& a, const int* blist, int blist_stride,
                              int T, int HKV) {
    using C = Cfg<Qs, Slice, F16LO>;
    constexpr size_t kShared = sizeof(SmemT<C>) + (F16LO ? sizeof(SmemLoT<C>) : size_t(0));
    static bool raised = false;
    if ((int) sh.block.x != C::Threads || (C::Qs > 1 && (int) sh.grid.x != (T + C::Qs - 1) / C::Qs) ||
        (int) sh.grid.y != HKV)
        return false;
    if (sh.shared != kShared) return false;
    if (!raised) {
        cudaFuncSetAttribute((const void*) &k_fa_prefill_sparse<Qs, Slice, C::Threads, F16LO>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (cudaFuncSetAttribute((const void*) &k_fa_prefill_sparse<Qs, Slice, C::Threads, F16LO>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kShared) != cudaSuccess)
            return false;
        raised = true;
    }
    (void) cudaGetLastError();
    k_fa_prefill_sparse<Qs, Slice, C::Threads, F16LO><<<sh.grid, sh.block, sh.shared, st>>>(a, blist, blist_stride);
    return cudaGetLastError() == cudaSuccess;
}

// Pool, select and launch the sparse FA on one stream. Returns false (and the caller keeps the dense launch)
// when the geometry, the tile, the shape, the device or the block count is not one this file can serve.
inline bool nemosparse_launch(dim3 grid, dim3 block, cudaStream_t st, const __half* Q, const __half* K,
                              const __half* V, float* O, int T, int P, int p0, int H, int HKV, int HD, int ctx,
                              float scale, Variant v, int topk, __half* kpool, int* blist, int blist_stride,
                              unsigned long long* prof = nullptr) {
    if (topk < 1 || topk > kSparseMaxList - kSparseWin) return false;
    if (blist_stride < topk + kSparseWin) return false;
    if (!nemofa::nemofa_geometry(H, HKV, HD)) return false;
    if ((int) v < 0 || (int) v >= nemofa::kVariantCount) return false;
    if (P <= 0 || P > ctx) return false;
    if (!nemofa::nemofa_available()) return false;
    int dev = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
    const size_t need = nemofa::nemofa_shared(v);
    if ((size_t) optin < need) return false;
    Shape sh;
    if (!nemofa::nemofa_shape(v, T, HKV, &sh)) return false;
    sh.grid = grid;
    sh.block = block;
    sh.shared = need;
    const int nb = (P + kSparseBlock - 1) / kSparseBlock;
    if (nb > kSparseMaxNb) return false;

    Args a;
    a.Q = Q; a.K = K; a.V = V; a.O = O;
    a.T = T; a.P = P; a.p0 = p0; a.H = H; a.HD = HD;
    a.stride_kv_h = P * HD;
    a.kv_row_stride = HD;
    a.kv_head_stride = P * HD;
    a.c_per = 0;
    a.part_acc = nullptr; a.part_m = nullptr; a.part_l = nullptr;
    a.scale = scale; a.prof = prof;

    k_pool_kv<<<dim3((unsigned) nb, (unsigned) HKV), (unsigned) HD, 0, st>>>(K, kpool, P, HD);
    const int Qs = tile_qs(v);
    k_block_select<<<dim3((unsigned) ((T + Qs - 1) / Qs), (unsigned) HKV), 256, 0, st>>>(a, kpool, blist,
                                                                                          blist_stride, nb, topk, Qs);
    switch (v) {
    case nemofa::k8x32: return launch_one_sparse<8, 32>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k4x64: return launch_one_sparse<4, 64>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k8x64: return launch_one_sparse<8, 64>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k16x16: return launch_one_sparse<16, 16>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k16x32: return launch_one_sparse<16, 32>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k12x64: return launch_one_sparse<12, 64>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k4x16: return launch_one_sparse<4, 16>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k8x16: return launch_one_sparse<8, 16>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k2x32: return launch_one_sparse<2, 32>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k1x64: return launch_one_sparse<1, 64>(sh, st, a, blist, blist_stride, T, HKV);
    case nemofa::k4x32lo: return launch_one_sparse<4, 32, true>(sh, st, a, blist, blist_stride, T, HKV);
    default: return launch_one_sparse<4, 32>(sh, st, a, blist, blist_stride, T, HKV);
    }
}

}  // namespace nemosparse